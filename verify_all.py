"""Run the public numerical checks. Stage numbers may be repeated on the command line."""
import sys
sys.dont_write_bytecode = True

import argparse
from pathlib import Path
from time import perf_counter
import unittest


def stage0():
    from tests.test_hygiene import check
    return check(Path(__file__).resolve().parent)


def stage1():
    from tests import test_core_safety
    from src.stage1_certification.certificates import run
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_core_safety)
    result=unittest.TextTestRunner(verbosity=1,stream=sys.stdout).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Core numerical tests failed.")
    return run()


def stage2():
    from src.stage2_blindspot.catalogues import run
    return run()


def stage3():
    from src.stage3_heavy_tail.certificate import run
    return run()


def stage4(cache):
    from src.stage4_hardware.replay import run
    return run(cache)


def stage5():
    from src.stage5_deployable.sampling import run
    from tests import test_statistics
    result = unittest.TextTestRunner(verbosity=1,stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromModule(test_statistics))
    if not result.wasSuccessful():
        raise RuntimeError("Transfer numerical tests failed.")
    assert run() == 250000
    return "350000 Willow + 298109 Kunlun, 7 exact conditional tests, 888/4440 timing band, 250000 DEM samples"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=int,action="append",choices=range(7),
                        help="run a stage (repeatable); default: all seven stages")
    import os
    parser.add_argument("--from-cache",nargs="?",const="",metavar="DIR",
                        help="also compare raw hardware in DIR or QEC_HW_CACHE")
    parser.add_argument("--no-latex",action="store_true",help="skip both LaTeX builds")
    parser.add_argument("--regen-figures",action="store_true",help="render and compare the five PDF/PNG pairs")
    args=parser.parse_args()
    cache = args.from_cache
    if cache == "":
        from src.stage4_hardware.sources import CACHE
        cache = os.environ.get("QEC_HW_CACHE") or CACHE
    def stage6():
        from src.stage6_paper.verify_manuscript import run
        return run(args.no_latex,args.regen_figures)
    stages={0:stage0,1:stage1,2:stage2,3:stage3,4:lambda:stage4(cache),5:stage5,6:stage6}
    if not __debug__:
        parser.error("Scientific checks require standard Python without optimization.")
    chosen=list(dict.fromkeys(args.stage if args.stage is not None else stages))
    for i in chosen:
        start=perf_counter()
        detail=stages[i]()
        print(f"Stage {i} PASS | {detail} | {perf_counter()-start:.2f} s",flush=True)
    print(f"{len(chosen)}/{len(chosen)} PASS",flush=True)


if __name__=="__main__":
    main()
