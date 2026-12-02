import argparse
import os
import os.path as osp
import subprocess

from sevenn import __version__

# python wrapper of patch_lammps.sh script
# importlib.resources is correct way to do these things
# but it changes so frequently to use
pair_e3gnn_dir = os.path.abspath(f'{os.path.dirname(__file__)}/../pair_e3gnn')

description = 'patch LAMMPS with e3gnn(7net) pair-styles before compile'


def add_parser(subparsers):
    ag = subparsers.add_parser('patch_lammps', help=description)
    add_args(ag)


def add_args(parser):
    ag = parser
    ag.add_argument('lammps_dir', help='Path to LAMMPS source', type=str)
    ag.add_argument('--d3', help='Enable D3 support', action='store_true')
    ag.add_argument(
        '--flashTP',
        '--enable_flash',
        dest='enable_flash',
        help='Enable flashTP',
        action='store_true',
    )
    ag.add_argument(
        '--oeq',
        '--enable_oeq',
        dest='enable_oeq',
        help='Enable OpenEquivariance',
        action='store_true',
    )
    ag.add_argument(
        '--jet',
        '--enable_jet',
        dest='jet',
        nargs='?',
        const='auto',
        default=None,
        metavar='SO',
        help='Enable jet; optional path to its .so (default: installed one)',
    )
    # cxx_standard is detected automatically


def run(args):
    lammps_dir = os.path.abspath(args.lammps_dir)

    print('Patching LAMMPS with the following settings:')
    print('  - LAMMPS source directory:', lammps_dir)

    cxx_standard = '17'  # always 17

    if args.d3:
        d3_support = '1'
        print('  - D3 support enabled')
    else:
        d3_support = '0'
        print('  - D3 support disabled')

    so_oeq = ''
    if args.enable_oeq:
        try:
            from openequivariance._torch.extlib import torch_ext_so_path
        except ImportError:
            raise ImportError('OpenEquivariance import failed.')

        so_oeq = torch_ext_so_path()
        if not osp.isfile(so_oeq):
            raise ValueError(f'OEQ .so file not found: {so_oeq}')
        print(f'  - OEQ support enabled: {so_oeq}')

    so_jet = ''
    if args.jet:
        if args.jet == 'auto':
            try:
                import jet_mlip
            except ImportError:
                raise ImportError('jet import failed.')
            so_jet = jet_mlip.library_path()
        else:
            so_jet = osp.abspath(args.jet)
        if not osp.isfile(so_jet):
            raise ValueError(f'jet .so file not found: {so_jet}')
        print(f'  - jet support enabled: {so_jet}')

    so_lammps = ''
    if args.enable_flash:
        try:
            import flashTP_e3nn.flashTP as hook
        except ImportError:
            raise ImportError('FlashTP import failed.')

        flash_dir = osp.abspath(osp.dirname(hook.__file__))

        so_files = []
        so_lammps = []
        for ls in os.listdir(flash_dir):
            fpath = osp.join(flash_dir, ls)
            if ls.endswith('.so'):
                so_files.append(fpath)
                if 'lammps' in ls:
                    so_lammps.append(fpath)
        if len(so_files) == 0:
            raise ValueError(
                f'FlashTP .so file not found. The dir searched: {flash_dir}'
            )
        if len(so_lammps) == 0:
            raise ValueError(
                f'FlashTP lammps .so file not found  The dir searched: {flash_dir}'
            )
        elif len(so_lammps) > 1:
            raise ValueError(f'More than 1 lammps .so files are found: {so_lammps}')
        so_lammps = so_lammps[0]

        print('  - FlashTP support enabled.')
    else:
        flash_dir = None

    script = f'{pair_e3gnn_dir}/patch_lammps.sh'
    cmd = f'{script} {lammps_dir} {cxx_standard} {d3_support}'

    if args.enable_flash:
        assert osp.isfile(so_lammps)
        cmd += f' {so_lammps}'
    else:
        cmd += ' NONE'

    if args.enable_oeq:
        assert osp.isfile(so_oeq)
        cmd += f' {so_oeq}'

    if args.jet:
        if not args.enable_oeq:
            cmd += ' NONE'  # positional: fill the oeq slot
        cmd += f' {so_jet}'

    res = subprocess.run(cmd.split())
    return res.returncode  # is it meaningless?


def main(args=None):
    ag = argparse.ArgumentParser(description=description)
    add_args(ag)
    run(ag.parse_args())


if __name__ == '__main__':
    main()
