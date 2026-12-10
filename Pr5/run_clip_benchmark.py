import argparse

from benchmark_clip import ClipBenchConfig, format_clip_report, run_clip_benchmark, save_clip_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", type=int, default=500_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--csv", default="clip_benchmark.csv")
    parser.add_argument("--charts", default="")
    args = parser.parse_args()
    config = ClipBenchConfig(segments=args.segments, repeats=args.repeats)
    report = run_clip_benchmark(config, lambda f, m: print(f"{f * 100:5.1f}%  {m}"))
    print(format_clip_report(report))
    save_clip_csv(report, args.csv)
    if args.charts:
        from plots_clip import save_clip_charts

        for path in save_clip_charts(report, args.charts):
            print(path)


if __name__ == "__main__":
    main()
