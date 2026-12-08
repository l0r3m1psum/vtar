"""FPGA programming and power recording on the PYNQ board (ZCU104).

With TVM >= 0.21 the board runs the C++ RPC server (the Python one needs
Python >= 3.9, PYNQ 2.7 has 3.8), these used to be RPC functions of
rpc_server.py. This script only needs PYNQ (no TVM) and runs with the Python of
PYNQ as root, run_vta_board.py calls it over ssh:

    sudo sh -c '. /etc/profile.d/xrt_setup.sh; /usr/local/share/pynq-venv/bin/python pynq_tools.py program vta.bit'
    ... pynq_tools.py record power.csv 0.05   # until SIGTERM/SIGINT
"""
import argparse
import asyncio
import signal
import sys
import time

def program(args) -> None:
    import pynq
    # PYNQ >= 2.7 (XRT device) needs an asyncio event loop (this script never
    # has one running; get_event_loop() is deprecated without one since 3.12).
    asyncio.set_event_loop(asyncio.new_event_loop())
    # Always (re)program: PYNQ loads its base overlay at boot. Overlay also
    # applies the PL clocks from the .hwh next to the .bit.
    pynq.Overlay(args.bitstream, download=True)
    print("Programmed", args.bitstream, flush=True)

def record(args) -> None:
    import pynq
    rails = pynq.get_rails()
    # power = voltage * current. 12V gives power to the whole board, 1V2 to
    # the DRAM and INT to the FPGA programmable logic.
    recorder = pynq.DataRecorder(rails["12V"].power, rails["1V2"].power, rails["INT"].power)
    stop = []
    def handler(signum, frame):
        stop.append(signum)
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    recorder.record(args.interval)
    print("Recording", flush=True)
    while not stop:
        time.sleep(0.01)
    recorder.stop()
    # Columns: [time (s), Mark, 12V, 1V2, INT] (power in W)
    frame = recorder.frame
    with open(args.output, "w") as f:
        f.write("time,mark,p12v,p1v2,pint\n")
        if len(frame):
            t = (frame.index - frame.index[0]).total_seconds()
            for ti, row in zip(t, frame.to_numpy()):
                f.write(",".join(str(v) for v in (ti, *row)) + "\n")
    print("Wrote", args.output, len(frame), "samples", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("program", help="Program the FPGA with a bitstream (.hwh next to it).")
    p.add_argument("bitstream")
    p.set_defaults(func=program)
    p = sub.add_parser("record", help="Record the power rails until SIGTERM/SIGINT.")
    p.add_argument("output", help="CSV file to write.")
    p.add_argument("interval", type=float, help="Sampling interval in seconds.")
    p.set_defaults(func=record)
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    sys.exit(main())
