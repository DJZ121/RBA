import json
from pathlib import Path

import torch
from PIL import Image


class ApiSampleExporter:
    """Persist attack outputs without participating in attack optimization."""

    def __init__(self, output_dir, dataset, source_model, config_path, eps, limit=0):
        self.output_dir = Path(output_dir)
        self.clean_dir = self.output_dir / 'clean_images'
        self.adversarial_dir = self.output_dir / 'adversarial_images'
        self.manifest_path = self.output_dir / 'manifest.jsonl'
        if self.manifest_path.exists() and self.manifest_path.stat().st_size > 0:
            raise FileExistsError(
                f'API export manifest already exists and will not be overwritten: {self.manifest_path}')
        self.clean_dir.mkdir(parents=True, exist_ok=True)
        self.adversarial_dir.mkdir(parents=True, exist_ok=True)
        self.limit = max(0, int(limit))
        self.saved = 0
        metadata = {
            'format_version': 1,
            'dataset': dataset,
            'source_model': source_model,
            'config_path': config_path,
            'eps_pixel_255': eps,
            'image_format': 'PNG',
            'notes': 'Images are the exact clean and adversarial tensors used by the source attack.',
        }
        with open(self.output_dir / 'metadata.json', 'w', encoding='utf-8') as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False)
        self._manifest = open(self.manifest_path, 'w', encoding='utf-8')

    @staticmethod
    def _save_tensor_png(tensor, path):
        array = (tensor.detach().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
        array = array.permute(1, 2, 0).numpy()
        Image.fromarray(array, mode='RGB').save(path, format='PNG', compress_level=3)

    def write_batch(self, clean_images, adversarial_images, image_ids, texts, adversarial_texts,
                    text_ids, local_img2txt, dataset):
        for local_image_id, global_image_id in enumerate(image_ids):
            if self.limit and self.saved >= self.limit:
                break
            clean_name = f'{int(global_image_id):06d}.png'
            adversarial_name = f'{int(global_image_id):06d}.png'
            clean_path = self.clean_dir / clean_name
            adversarial_path = self.adversarial_dir / adversarial_name
            self._save_tensor_png(clean_images[local_image_id], clean_path)
            self._save_tensor_png(adversarial_images[local_image_id], adversarial_path)
            captions = []
            for local_text_id in local_img2txt[local_image_id]:
                captions.append({
                    'text_id': int(text_ids[local_text_id]),
                    'clean': texts[local_text_id],
                    'adversarial': adversarial_texts[local_text_id],
                })
            row = {
                'image_id': int(global_image_id),
                'dataset_image': dataset.image[int(global_image_id)],
                'clean_image': str(clean_path.relative_to(self.output_dir)),
                'adversarial_image': str(adversarial_path.relative_to(self.output_dir)),
                'captions': captions,
            }
            self._manifest.write(json.dumps(row, ensure_ascii=False) + '\n')
            self._manifest.flush()
            self.saved += 1

    def close(self):
        if not self._manifest.closed:
            self._manifest.close()
