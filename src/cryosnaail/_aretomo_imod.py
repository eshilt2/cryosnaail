from cryoet_alignment.io.cryoet_data_portal import Alignment
from cryoet_alignment import read, write 
from subprocess import run
import os
def aretomo_to_imod(aln, tilt_shape, pixel_size):
    """Convert an AreTomo3 alignment to an IMOD alignment.

    Parameters
    ----------
    aln : cryoet_alignment.io.aretomo3.AreTomo3ALN
        Alignment read from an AreTomo3 ``.aln`` file.
    tilt_shape : tuple of int
        Tilt series shape in IMOD order (x, y, number of tilts).
    pixel_size : float
        Tilt series pixel size in Angstrom.

    Returns
    -------
    cryoet_alignment.io.imod.ImodAlignment
        The IMOD alignment. Write it with ``cryoet_alignment.write``.
    """
    aretomo_aln = Alignment.from_aretomo3(aln)
    imod_aln = aretomo_aln.to_imod(ts_size=tilt_shape, ts_spacing=pixel_size)

    return imod_aln

def imod_to_aretomo(aln,            # read (past tense) in alignment file 
                    tilt_shape,     # shape of the tilt series (layers should be 3rd) 
                    tilt_com_path   # path to tilt.com file where alpha offset can be found
                    ):
    """Convert an IMOD alignment to an AreTomo3 alignment, applying the alpha offset from ``tilt.com``.

    Parameters
    ----------
    aln : cryoet_alignment.io.imod.ImodAlignment
        IMOD alignment from ``cryoet_alignment.read``.
    tilt_shape : tuple of int
        Tilt series shape in IMOD order (x, y, number of tilts).
    tilt_com_path : str
        Path to the ``tilt.com`` file.

    Returns
    -------
    cryoet_alignment.io.aretomo3.AreTomo3ALN
        The AreTomo3 alignment.
    """
    if hasattr(aln, 'xf') == True:
        imod_aln = Alignment.from_imod(aln)

        aretomo3_alignment = imod_aln.to_aretomo(ts_size=tilt_shape)

        for line in open(tilt_com_path):
            if re.findall(r'OFFSET*', line) == ['OFFSET']:
                match = re.findall(r'[0-9]+.[0-9]+', line)
                alphaOffset = float(match[0])
                aretomo3_alignment = fix_alpha_offset(aretomo3_alignment, alphaOffset)
    return aretomo3_alignment

def reconstruction(aretomo_path, outdir_path, tilt_series_suffix, serial = 1, wbp = 1, flipvol = 1, volz = 1500, atbin = 4, gpu =0, cs = 0.01):
    """Reconstruct with AreTomo3 (``-Cmd 2``) using an existing alignment.

    Writes and runs a bash script called ``aretomo_cmd`` in ``outdir_path``.

    Parameters
    ----------
    aretomo_path : str
        Path to the AreTomo3 executable.
    outdir_path : str
        Directory with the tilt series and ``.aln`` file, which also receives the output. Must end with ``/``.
    tilt_series_suffix : str
        Tilt series file suffix, for example ``".mrc"``.
    serial : int, default 1
        Passed to ``-Serial``.
    wbp : int, default 1
        Passed to ``-Wbp``.
    flipvol : int, default 1
        Passed to ``-FlipVol``.
    volz : int, default 1500
        Passed to ``-VolZ``.
    atbin : int, default 4
        Passed to ``-AtBin``.
    gpu : int, default 0
        Passed to ``-Gpu``.
    cs : float, default 0.01
        Passed to ``-Cs``.
    """
    cmd = f"""#!/bin/bash
        ml cuda/cuda-11.3.1
        {aretomo_path} \
        -InPrefix {outdir_path} \
        -InSuffix {tilt_series_suffix} \
        -OutDir {outdir_path} \
        -Cmd 2 \
        -Serial {serial} \
        -Wbp {wbp} \
        -FlipVol {flipvol} \
        -VolZ {volz} \
        -AtBin {atbin} \
        -Gpu {gpu} \
        -Cs {cs}
    """
    with open(outdir_path + 'aretomo_cmd', "w") as f:
        f.write(cmd)
    os.chmod(outdir_path + 'aretomo_cmd', 0o755)
    run(f'./aretomo_cmd', shell = True, executable="/bin/bash",cwd=outdir_path)
    print('')
