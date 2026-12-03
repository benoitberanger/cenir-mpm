"""Sanity check of the fake MRI session (fake_session.py), shared by all the tests."""


def test_fake_session(session):
    """One file of each kind: compressed, plain, multi-echo, phase, and the decoy."""
    assert (session / "S02_T1w"          / "S02_T1w.nii.gz"         ).is_file()
    assert (session / "S05_BOLD_run1_PA" / "S05_BOLD_run1_PA.nii"   ).is_file()
    assert (session / "S07_BOLD_run2_AP" / "S07_BOLD_run2_AP.nii.gz").is_file()
    assert (session / "S10_MPM_PDw_ND"   / "S10_MPM_PDw_ND_e1.nii"  ).is_file()
    assert (session / "S13_MPM_PDw"      / "S13_MPM_PDw_e6_ph.nii"  ).is_file()
    assert (session / "S99_BOLD_run1_AP"                            ).is_file()
