from pathlib import Path
import re

root = Path("experiments")
if not root.exists():
    raise SystemExit("ERROR: experiments/ directory not found")

psnr_re = re.compile(
    r"psnr\s*:\s*([0-9]+(?:\.[0-9]+)?)"
    r".*?(?:Best\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*@\s*([0-9,]+)\s*iter)?",
    re.I
)

for exp in sorted(p for p in root.iterdir() if p.is_dir()):
    logs = [
        p for p in exp.rglob("*")
        if p.is_file() and p.suffix.lower() in {".log", ".txt"}
    ]
    matches = []
    for log in logs:
        try:
            lines = log.read_text(errors="ignore").splitlines()
        except OSError:
            continue
        for line_no, line in enumerate(lines, 1):
            m = psnr_re.search(line)
            if m:
                value = float(m.group(1))
                best = float(m.group(2)) if m.group(2) else None
                iteration = m.group(3).replace(",", "") if m.group(3) else ""
                matches.append((value, best, iteration, log, line_no))

    checkpoints = [
        p for p in exp.rglob("*.pth") if p.is_file()
    ]

    if not matches and not checkpoints:
        continue

    print("\n" + "=" * 100)
    print("EXPERIMENT:", exp.name)

    if matches:
        best_match = max(matches, key=lambda x: x[1] if x[1] is not None else x[0])
        latest = matches[-1]
        print(f"PSNR log entries: {len(matches)}")
        print(
            f"Highest logged PSNR: {best_match[1] if best_match[1] is not None else best_match[0]:.4f} dB"
            f" | iteration: {best_match[2] or 'not recorded'}"
        )
        print(f"Latest PSNR entry: {latest[0]:.4f} dB")
        print(f"Source: {best_match[3]}:{best_match[4]}")
        print("Last 5 PSNR records:")
        for value, best, it, log, line_no in matches[-5:]:
            print(f"  {log}:{line_no} | PSNR={value:.4f} | Best={best} | iter={it}")
    else:
        print("No PSNR lines found in experiment logs.")

    print("Checkpoints:")
    for ckpt in sorted(checkpoints):
        print(f"  {ckpt} ({ckpt.stat().st_size / (1024**2):.1f} MB)")
