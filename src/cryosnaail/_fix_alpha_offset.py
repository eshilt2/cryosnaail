import re

def find_alpha_offset_etomo(tilt_com_path):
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
    
    old_alpha = original_aln.AlphaOffset
    original_aln.AlphaOffset = alpha_tilt
    dif_alnmt = alpha_tilt - old_alpha
    for algnmt in original_aln.GlobalAlignments:
        algnmt.tilt = algnmt.tilt + dif_alnmt
    return original_aln

