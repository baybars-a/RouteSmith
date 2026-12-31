"""Download, check and group the generic historical panel."""

import argparse

from _bootstrap import ROOT

from data.xroutebench import CONFIG, config, prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG, type=type(ROOT))
    panel = prepare(config(parser.parse_args().config))
    print(panel.meta.groupby(["split", "family"]).size())
