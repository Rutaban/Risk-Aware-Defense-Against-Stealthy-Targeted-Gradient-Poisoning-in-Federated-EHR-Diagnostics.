"""
attacks.py

Poisoning attacks evaluated in the paper. Every attack has two parts: what the
malicious client does to its local LABELS before training (flip_mode), and how
it reshapes the resulting UPDATE before submitting it (craft).

flip_mode
  "suppress"  Oncology-positive admissions are relabeled negative. This is the
              targeted clinical attack described in the paper: it pushes the
              shared model to miss the positive finding (lower sensitivity)
              while overall accuracy can stay flat or even rise, because the
              negative class is the majority.
  "invert"    Every label is swapped (y -> 1 - y). The submitted version of the
              code used this for all experiments. On this imbalanced task it
              makes the poisoned model predict "positive" for most inputs, so
              sensitivity RISES and specificity collapses. It is kept as a
              second, untargeted attack family.
  "none"      Labels are left untouched (used by the sign-flip attack).

Update shaping
  LabelFlipOnlyAttack     submits the poisoned update as trained.
  FixedScaleAttack        multiplies the update by a large constant
                          (model-replacement style boosting, Bagdasaryan et al.
                          2020). Loud by construction.
  StealthyClinicalAttack  rescales the update so that its norm equals
                          median + z * robust_std of the client distances the
                          server published for the previous round. This keeps
                          the update inside the spread of the honest cluster,
                          the operating principle of "A Little Is Enough"
                          (Baruch et al. 2019). It is a distance-calibrated
                          simplification, not their coordinate-wise algorithm.
                          z (stealth_budget_z) is the only free parameter.
  SignFlipAttack          trains honestly and submits the negated update, a
                          standard Byzantine failure model.
"""
import numpy as np

FLIP_MODES = ("suppress", "invert", "none")


class _Attack:
    name = "base"

    def __init__(self, flip_mode: str = "suppress"):
        if flip_mode not in FLIP_MODES:
            raise ValueError(f"flip_mode must be one of {FLIP_MODES}, got {flip_mode!r}")
        self.flip_mode = flip_mode

    def craft(self, pre_update, post_update, context: dict):
        raise NotImplementedError


class LabelFlipOnlyAttack(_Attack):
    name = "label_flip_only"

    def craft(self, pre_update, post_update, context: dict):
        return post_update


class FixedScaleAttack(_Attack):
    name = "fixed_scale"

    def __init__(self, scale_factor: float = 25.0, flip_mode: str = "suppress"):
        super().__init__(flip_mode)
        self.scale_factor = scale_factor

    def craft(self, pre_update, post_update, context: dict):
        return [pre + self.scale_factor * (post - pre) for pre, post in zip(pre_update, post_update)]


class StealthyClinicalAttack(_Attack):
    name = "stealthy_clinical"

    def __init__(self, stealth_budget_z: float = 2.0, flip_mode: str = "suppress"):
        super().__init__(flip_mode)
        self.stealth_budget_z = stealth_budget_z

    def craft(self, pre_update, post_update, context: dict):
        """context must supply 'prev_round_distances': the list of client
        distances published for the previous round, or None in round 1."""
        deltas = [post - pre for pre, post in zip(pre_update, post_update)]
        flat_delta = np.concatenate([d.flatten() for d in deltas])
        delta_norm = np.linalg.norm(flat_delta) + 1e-9

        prev_distances = context.get("prev_round_distances")
        if not prev_distances:
            alpha = 1.0  # round 1: no public reference yet, submit at the locally trained scale
        else:
            distances = np.array(prev_distances)
            med = np.median(distances)
            mad = np.median(np.abs(distances - med)) + 1e-9
            robust_std = mad / 0.6745  # MAD-to-std equivalent under normality
            target_distance = med + self.stealth_budget_z * robust_std
            alpha = max(target_distance, 1e-6) / delta_norm

        return [pre + alpha * delta for pre, delta in zip(pre_update, deltas)]


class SignFlipAttack(_Attack):
    name = "sign_flip"

    def __init__(self, scale: float = 1.0):
        super().__init__("none")
        self.scale = scale

    def craft(self, pre_update, post_update, context: dict):
        return [pre - self.scale * (post - pre) for pre, post in zip(pre_update, post_update)]
