import numpy as np
import torch
import copy
import re
from pathlib import Path
import torch.nn.functional as F
from utils import get_filter_words

filter_words = get_filter_words()
_SAFE_WORD = re.compile(r"^[a-z][a-z-]*[a-z]$")
_EMBEDDING_CACHE = {}
_SEMANTIC_ENCODER_CACHE = {}
_WORDNET = None
_WORDNET_READY = None


class TextAttacker():
    def __init__(self, ref_net, tokenizer, netG=None, z=None, model_name=None, device='cuda',temperature=0.1,
                alpha=None, min_norm=None, max_norm=None, adv_words=None, lr=2e-4, cls=False,max_length=30, 
                number_perturbation=1, topk=10, threshold_pred_score=0.3, batch_size=32,
                semantic_threshold=0.97, word_similarity_threshold=0.45,
                semantic_encoder=None, sentence_semantic_threshold=0.92,
                sentence_semantic_weight=1.5):
        self.ref_net = ref_net
        self.tokenizer = tokenizer
        self.max_length = max_length
        # epsilon_txt
        self.num_perturbation = number_perturbation
        self.threshold_pred_score = threshold_pred_score
        self.topk = topk
        self.batch_size = batch_size
        self.cls = cls
        self.model_name = model_name
        self.temperature = temperature
        self.alpha = alpha
        self.adv_words = adv_words
        self.min_norm = min_norm
        self.max_norm = max_norm
        self.semantic_threshold = semantic_threshold
        self.word_similarity_threshold = word_similarity_threshold
        self.semantic_encoder = semantic_encoder
        self.sentence_semantic_threshold = sentence_semantic_threshold
        self.sentence_semantic_weight = sentence_semantic_weight

    def get_adv_text(self, net, texts):
        device = self.ref_net.device
        text_inputs = self.tokenizer(texts, padding='max_length', truncation=True, max_length=self.max_length,
                                     return_tensors='pt').to(device)

        # original state
        origin_output = net.inference_text(text_inputs)
        if self.cls:
            origin_embeds = origin_output['text_feat'][:, 0, :].detach()
        else:
            origin_embeds = origin_output['text_feat'].flatten(1).detach()
        final_adverse = []
        for i, text in enumerate(texts):
            # word importance eval
            important_scores = self.get_important_scores(text, net, origin_embeds[i], self.batch_size, self.max_length)

            list_of_index = sorted(enumerate(important_scores), key=lambda x: x[1], reverse=True)

            words, sub_words, keys = self._tokenize(text)
            final_words = copy.deepcopy(words)
            change = 0

            for top_index in list_of_index:
                if not self.adv_words or change >= len(self.adv_words):
                    break

                tgt_word = words[top_index[0]]
                if tgt_word in filter_words:
                    continue
                if keys[top_index[0]][0] > self.max_length - 2:
                    continue

                replacement = self._select_safe_replacement(net, words, top_index[0], self.adv_words[change],
                                                            origin_embeds[i], device)
                change = change + 1
                if replacement is None:
                    continue
                final_words[top_index[0]] = replacement

            final_adverse.append(' '.join(final_words))

        return final_adverse

    def _candidate_list(self, candidates):
        if isinstance(candidates, (list, tuple)):
            return list(candidates)
        return [candidates]

    def _is_safe_token(self, token, original_word):
        if token is None:
            return False
        token = str(token).strip().lower()
        original_word = str(original_word).strip().lower()
        if not token or token == original_word:
            return False
        if token in filter_words or token.startswith('##') or '##' in token:
            return False
        if not _SAFE_WORD.match(token):
            return False
        if len(token) < 3 or len(token) > 20:
            return False
        return True

    def _text_feature(self, net, texts, device):
        text_inputs = self.tokenizer(texts, padding='max_length', truncation=True, max_length=self.max_length,
                                     return_tensors='pt').to(device)
        output = net.inference_text(text_inputs)
        if self.cls:
            return output['text_feat'][:, 0, :]
        return output['text_feat'].flatten(1)

    def _load_semantic_encoder(self, device):
        if not self.semantic_encoder:
            return None
        cache_key = (str(self.semantic_encoder), str(device))
        if cache_key in _SEMANTIC_ENCODER_CACHE:
            return _SEMANTIC_ENCODER_CACHE[cache_key]
        try:
            from transformers import AutoModel, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.semantic_encoder, local_files_only=True)
            model = AutoModel.from_pretrained(self.semantic_encoder, local_files_only=True).to(device)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad = False
            _SEMANTIC_ENCODER_CACHE[cache_key] = (tokenizer, model)
            return _SEMANTIC_ENCODER_CACHE[cache_key]
        except Exception:
            _SEMANTIC_ENCODER_CACHE[cache_key] = None
            return None

    def _sentence_semantic_feature(self, texts, device):
        encoder = self._load_semantic_encoder(device)
        if encoder is None:
            return None
        tokenizer, model = encoder
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors='pt').to(device)
        outputs = model(**inputs)
        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs['attention_mask'].unsqueeze(-1).float()
        pooled = (token_embeddings * attention_mask).sum(dim=1) / attention_mask.sum(dim=1).clamp_min(1.0)
        return F.normalize(pooled, dim=-1)

    def _select_safe_replacement(self, net, words, word_index, candidates, origin_embed, device):
        original_word = words[word_index]
        synonym_set = self._synonym_set(original_word)
        valid_candidates = []
        for rank, candidate in enumerate(self._candidate_list(candidates)):
            candidate = str(candidate).strip().lower()
            if not self._is_safe_token(candidate, original_word):
                continue
            if synonym_set is not None and candidate not in synonym_set:
                continue
            word_similarity = self._word_similarity(original_word, candidate, device)
            if word_similarity < self.word_similarity_threshold:
                continue
            valid_candidates.append((candidate, rank, word_similarity))

        if not valid_candidates:
            return None

        trial_texts = []
        trial_meta = []
        original_text = ' '.join(words)
        for candidate, rank, word_similarity in valid_candidates:
            replaced = copy.deepcopy(words)
            replaced[word_index] = candidate
            trial_meta.append((candidate, rank, word_similarity))
            trial_texts.append(' '.join(replaced))

        with torch.no_grad():
            trial_embeds = self._text_feature(net, trial_texts, device)
            semantic_scores = F.cosine_similarity(
                trial_embeds,
                origin_embed.unsqueeze(0).expand_as(trial_embeds),
                dim=-1,
            )
            sentence_features = self._sentence_semantic_feature([original_text] + trial_texts, device)
            if sentence_features is None:
                sentence_semantic_scores = None
            else:
                sentence_semantic_scores = F.cosine_similarity(
                    sentence_features[1:],
                    sentence_features[:1].expand(sentence_features.size(0) - 1, -1),
                    dim=-1,
                )

        best_candidate = None
        best_score = None
        denom = max(len(self._candidate_list(candidates)) - 1, 1)
        for idx, ((candidate, rank, word_similarity), semantic_score) in enumerate(zip(trial_meta, semantic_scores)):
            semantic_value = float(semantic_score.item())
            if semantic_value < self.semantic_threshold:
                continue
            sentence_semantic_value = None
            if sentence_semantic_scores is not None:
                sentence_semantic_value = float(sentence_semantic_scores[idx].item())
                if sentence_semantic_value < self.sentence_semantic_threshold:
                    continue
            attack_rank_score = 1.0 - min(rank, denom) / denom
            score = attack_rank_score + 0.6 * word_similarity + 1.2 * semantic_value
            if sentence_semantic_value is not None:
                score = score + self.sentence_semantic_weight * sentence_semantic_value
            if best_score is None or score > best_score:
                best_candidate = candidate
                best_score = score
        return best_candidate

    def _synonym_set(self, word):
        global _WORDNET, _WORDNET_READY
        if _WORDNET_READY is False:
            return None
        if _WORDNET_READY is None:
            try:
                from nltk.corpus import wordnet as wn
                try:
                    import nltk
                    data_path = '/home/djz/disk8t/djz/dataset_model/nltk_data'
                    if data_path not in nltk.data.path:
                        nltk.data.path.append(data_path)
                except Exception:
                    pass
                wn.synsets('test')
                _WORDNET = wn
                _WORDNET_READY = True
            except Exception:
                _WORDNET_READY = False
                return None

        synonyms = set()
        for synset in _WORDNET.synsets(str(word).lower().replace('-', '_')):
            for lemma in synset.lemmas():
                candidate = lemma.name().replace('_', '-').lower()
                if self._is_safe_token(candidate, word):
                    synonyms.add(candidate)
        return synonyms if synonyms else None

    def _embedding_name(self):
        if self.model_name in ['ALBEF', 'TCL', 'BLIP', 'XVLM']:
            return self.model_name
        if self.model_name in ['ViT-B/16', 'RN101']:
            return 'CLIP'
        return None

    def _load_word_embeddings(self, device):
        name = self._embedding_name()
        if name is None:
            return None
        cache_key = (name, str(device))
        if cache_key in _EMBEDDING_CACHE:
            return _EMBEDDING_CACHE[cache_key]
        path = Path(f'word_embedding_{name}.pth')
        if not path.is_file():
            return None
        embeddings = torch.load(str(path), map_location=device).float().to(device)
        _EMBEDDING_CACHE[cache_key] = embeddings
        return embeddings

    def _token_id(self, token):
        if hasattr(self.tokenizer, 'convert_tokens_to_ids'):
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            unk_id = getattr(self.tokenizer, 'unk_token_id', None)
            if token_id is not None and token_id != unk_id:
                return int(token_id)
        if hasattr(self.tokenizer, '_convert_token_to_id'):
            token_id = self.tokenizer._convert_token_to_id(token)
            unk_id = getattr(self.tokenizer, 'unk_token_id', None)
            if token_id is not None and token_id != unk_id:
                return int(token_id)
        return None

    def _word_similarity(self, original_word, candidate, device):
        embeddings = self._load_word_embeddings(device)
        if embeddings is None:
            return 0.0
        original_id = self._token_id(original_word)
        candidate_id = self._token_id(candidate)
        if original_id is None or candidate_id is None:
            return 0.0
        if original_id >= embeddings.size(0) or candidate_id >= embeddings.size(0):
            return 0.0
        original_embed = embeddings[original_id]
        candidate_embed = embeddings[candidate_id]
        return float(F.cosine_similarity(original_embed.unsqueeze(0), candidate_embed.unsqueeze(0), dim=-1).item())
        return None

    def _tokenize(self, text):
        words = text.split(' ')

        sub_words = []
        keys = []
        index = 0
        for word in words:
            sub = self.tokenizer.tokenize(word)
            sub_words += sub
            keys.append([index, index + len(sub)])
            index += len(sub)

        return words, sub_words, keys

    def _get_masked(self, text):
        words = text.split(' ')
        len_text = len(words)
        masked_words = []
        for i in range(len_text):
            masked_words.append(words[0:i] + ['[UNK]'] + words[i + 1:])
        # list of words
        return masked_words

    def get_important_scores(self, text, net, origin_embeds, batch_size, max_length):
        device = origin_embeds.device

        masked_words = self._get_masked(text)
        masked_texts = [' '.join(words) for words in masked_words]  # list of text of masked words

        masked_embeds = []
        for i in range(0, len(masked_texts), batch_size):
            masked_text_input = self.tokenizer(masked_texts[i:i + batch_size], padding='max_length', truncation=True,
                                               max_length=max_length, return_tensors='pt').to(device)
            masked_output = net.inference_text(masked_text_input)
            if self.cls:
                masked_embed = masked_output['text_feat'][:, 0, :].detach()
            else:
                masked_embed = masked_output['text_feat'].flatten(1).detach()
            masked_embeds.append(masked_embed)
        masked_embeds = torch.cat(masked_embeds, dim=0)

        criterion = torch.nn.KLDivLoss(reduction='none')

        import_scores = criterion(masked_embeds.log_softmax(dim=-1),
                                  origin_embeds.softmax(dim=-1).repeat(len(masked_texts), 1))

        return import_scores.sum(dim=-1)
