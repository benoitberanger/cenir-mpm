"""Sanity check of the fake MRI session (fake_session.py), shared by all the tests."""


def test_fake_session(session):
    """One file of each kind: compressed, plain, multi-echo, phase, B1 map, the decoy, and the files in the 2 subdirs."""
    assert (session / "S02_T1w"                / "S02_T1w.nii.gz"            ).is_file()
    assert (session / "S05_BOLD_run1_PA"       / "S05_BOLD_run1_PA.nii"      ).is_file()
    assert (session / "S07_BOLD_run2_AP"       / "S07_BOLD_run2_AP.nii.gz"   ).is_file()
    assert (session / "S10_MPM_PDw_ND"         / "S10_MPM_PDw_ND_e1.nii"     ).is_file()
    assert (session / "S13_MPM_PDw"            / "S13_MPM_PDw_e6_ph.nii"     ).is_file()
    assert (session / "S19_b1map_3DREAM_relB1" / "S19_b1map_3DREAM_relB1.nii").is_file()
    assert (session / "S21_b1map_satTFL"       / "S21_b1map_satTFL.nii"      ).is_file()
    assert (session / "S99_BOLD_run1_AP"                                     ).is_file()
    assert (session / "S02_T1w" / "native" / "c1S02_T1w.nii"                 ).is_file()
    assert (session / "S02_T1w" / "mni"    / "wS02_T1w.nii"                  ).is_file()
