import math


class AdaptiveLRScheduler:
    def __init__(self, optimizer, base_lrs, max_steps, multipliers=(2.0, 1.0, 0.3),
                 stage_ratios=(0.4, 0.35, 0.25), patience=None, min_delta=1e-4):
        self.optimizer = optimizer
        self.base_lrs = list(base_lrs)
        self.max_steps = max(1, int(max_steps))
        self.multipliers = tuple(multipliers)
        self.min_delta = float(min_delta)
        self.patience = patience if patience is not None else max(3, min(8, self.max_steps // 5))
        self.stage = 0
        self.stage_step = 0
        self.best_loss = None
        self.stale_steps = 0
        self.stage_limits = self._make_stage_limits(stage_ratios)
        self._apply_lr()

    def _make_stage_limits(self, ratios):
        limits = [max(1, int(round(self.max_steps * ratio))) for ratio in ratios]
        diff = self.max_steps - sum(limits)
        limits[-1] = max(1, limits[-1] + diff)
        return limits

    def _apply_lr(self):
        multiplier = self.multipliers[self.stage]
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * multiplier

    def _advance_stage(self):
        if self.stage >= len(self.multipliers) - 1:
            return False
        self.stage += 1
        self.stage_step = 0
        self.best_loss = None
        self.stale_steps = 0
        self._apply_lr()
        return True

    def step(self, loss):
        current = float(loss.detach().item()) if hasattr(loss, "detach") else float(loss)
        self.stage_step += 1

        if self.best_loss is None:
            self.best_loss = current
            improved = True
        else:
            threshold = self.min_delta * max(1.0, math.fabs(self.best_loss))
            improved = current < self.best_loss - threshold
            if improved:
                self.best_loss = current

        self.stale_steps = 0 if improved else self.stale_steps + 1
        stage_done = self.stage_step >= self.stage_limits[self.stage]
        plateau = self.stale_steps >= self.patience

        if stage_done or plateau:
            if not self._advance_stage() and plateau:
                return True
        return False
