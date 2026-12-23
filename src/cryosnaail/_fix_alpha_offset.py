import re

def find_alpha_offset_etomo(tilt_com_path):
    """Read the alpha (tilt-angle) offset from an etomo ``tilt.com`` file.

    Parameters
    ----------
    tilt_com_path : str
        Path to the ``tilt.com`` file.

    Returns
    -------
    float
        The offset in degrees, or 0 if none is found.
    """
    alphaOffset = 0
    for line in open(tilt_com_path):
        if 'OFFSET' in line:
            match = re.findall(r'-?\d+\.\d+', line)
            if match:
                alphaOffset = float(match[0])
        

    return alphaOffset

def fix_alpha_offset(
                   original_aln,                  # class   : class from aretomo3 generated .aln file used for initially aligned tomogram
                   alpha_tilt = None,             # int     : correct Alpha Offset if known
                   ):
    """Apply a corrected alpha offset to an AreTomo3 alignment, in place.

    Parameters
    ----------
    original_aln : cryoet_alignment.io.aretomo3.AreTomo3ALN
        Alignment to modify.
    alpha_tilt : float
        Correct alpha offset in degrees, for example from [`find_alpha_offset_etomo`][cryosnaail.find_alpha_offset_etomo].

    Returns
    -------
    cryoet_alignment.io.aretomo3.AreTomo3ALN
        The modified alignment.
    """
    old_alpha = original_aln.AlphaOffset
    original_aln.AlphaOffset = alpha_tilt
    dif_alnmt = alpha_tilt - old_alpha
    for algnmt in original_aln.GlobalAlignments:
        algnmt.tilt = algnmt.tilt + dif_alnmt
    return original_aln

