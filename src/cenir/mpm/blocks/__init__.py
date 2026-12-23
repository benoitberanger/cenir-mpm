"""Blocks: the small workflows, ONE task each. They are plugged into the pipelines (cenir.mpm.pipelines), or run alone.

  blocks.b1map    B1mapPreprocessing    B1+ field registered onto a target, resliced, scaled, smoothed (ANTs)
  blocks.masking  MultiContrastMasking  one mask per contrast, merged into one (SynthStrip, QSMxT)

To add a block: see "For the developer" in help(cenir.mpm).
"""
