#!/usr/bin/env python3
from pathlib import Path
import subprocess
import shutil
import argparse
import sys
import re


def run(cmd, cwd=None):
    print("[RUN]", " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=cwd, check=True)


def check_command_exists(cmd_name: str) -> bool:
    if shutil.which(cmd_name) is None:
        print(f"[ERROR] Command not found: {cmd_name}")
        return False
    return True


def extract_matplotlib_preamble(pgf_path: Path) -> str:
    """
    Matplotlib PGF 파일 내부 주석에 들어있는 LaTeX preamble 추출
    """
    lines = pgf_path.read_text(encoding="utf-8", errors="replace").splitlines()

    start = None
    for i, line in enumerate(lines):
        if "Matplotlib used the following preamble" in line:
            start = i + 1
            break

    if start is None:
        print(f"[WARN] No matplotlib preamble found in {pgf_path.name}")
        return r"""
\def\mathdefault#1{#1}
\everymath=\expandafter{\the\everymath\displaystyle}
\usepackage{amsmath}
\usepackage{amssymb}
"""

    preamble_lines = []

    for line in lines[start:]:
        # 진짜 preamble 종료 줄만 종료로 인식
        if line == "%%":
            break

        if line.startswith("%%   "):
            preamble_lines.append(line[5:])
        elif line.startswith("%%"):
            preamble_lines.append(line[2:].lstrip())
        else:
            break

    preamble = "\n".join(preamble_lines)

    # 안전장치
    if r"\def\mathdefault#1{#1}" not in preamble:
        preamble = r"\def\mathdefault#1{#1}" + "\n" + preamble

    if r"\usepackage{amsmath}" not in preamble:
        preamble += "\n\\usepackage{amsmath}"

    return preamble


def fix_math_font_only(preamble: str) -> str:
    """
    text font는 유지하고, math font만 덜 두껍게 보이게 조정
    - newtxtext는 유지
    - newtxmath는 제거
    """
    fixed_lines = []

    for line in preamble.splitlines():
        stripped = line.strip()

        if stripped == r"\usepackage{newtxmath}":
            continue

        fixed_lines.append(line)

    preamble = "\n".join(fixed_lines)

    if r"\usepackage{amsmath}" not in preamble:
        preamble += "\n\\usepackage{amsmath}"
    if r"\usepackage{amssymb}" not in preamble:
        preamble += "\n\\usepackage{amssymb}"

    return preamble


def strip_all_math_bold_commands(text: str) -> str:
    """
    PGF 본문 안의 bold 명령을 전부 제거한다.
    x축 tick, y축 tick, 좌/우 y축 tick, 축 제목 수식까지 모두 bold 해제.
    """

    # \boldsymbol{...}, \mathbf{...}, \bm{...}, \textbf{...} 제거
    pattern = re.compile(
        r"\\(?:boldsymbol|mathbf|bm|textbf)\{((?:[^{}]|\{[^{}]*\})*)\}"
    )

    prev = None
    while prev != text:
        prev = text
        text = pattern.sub(lambda m: m.group(1), text)

    # tick label에 \bfseries가 직접 들어간 경우 제거
    text = re.sub(r"\\bfseries\s*", "", text)

    # fontseries로 bold가 들어간 경우 제거
    text = re.sub(r"\\fontseries\{b\}\\selectfont\s*", "", text)
    text = re.sub(r"\\fontseries\{bx\}\\selectfont\s*", "", text)

    # math bold 모드 제거
    text = re.sub(r"\\boldmath\s*", "", text)
    text = re.sub(r"\\mathversion\{bold\}", "", text)

    return text

def demath_numeric_tick_labels(text: str) -> str:
    """
    숫자 tick label을 math mode에서 plain text로 바꾼다.

    예:
      $\\mathdefault{0.2}$ -> 0.2
      $\\mathdefault{1}$   -> 1
      $\\displaystyle\\mathdefault{20}$ -> 20

    이렇게 해야 x/y축 tick 숫자가 수식 폰트가 아니라 일반 텍스트 폰트로 렌더링된다.
    """

    number = r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?"

    # $\mathdefault{0.2}$, $\displaystyle\mathdefault{0.2}$
    text = re.sub(
        rf"\$(?:\\displaystyle\s*)?\\mathdefault\{{({number})\}}\$",
        lambda m: m.group(1),
        text,
    )

    # 혹시 $0.2$, $\displaystyle 0.2$ 형태인 경우
    text = re.sub(
        rf"\$(?:\\displaystyle\s*)?({number})\$",
        lambda m: m.group(1),
        text,
    )

    return text

def bold_numeric_math_tokens(text: str) -> str:
    """
    숫자만 들어있는 math token만 bold 처리
    예:
      $1$ -> $\mathbf{1}$
      $0.2$ -> $\mathbf{0.2}$
      $\mathdefault{1.0}$ -> $\mathbf{1.0}$
      $\displaystyle 20$ -> $\displaystyle \mathbf{20}$
      $\displaystyle \mathdefault{6,100}$ -> $\displaystyle \mathbf{6,100}$

    목적:
    - x축 / y축 tick 숫자들을 bold
    - 제목 속 수식 J(\eta), p_k(\eta) 같은 건 건드리지 않음
    """

    # $\displaystyle \mathdefault{1.0}$ 또는 $\mathdefault{1.0}$
    pattern1 = re.compile(
        r"\$(\\displaystyle\s*)?\\mathdefault\{([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\}\$"
    )

    def repl1(m):
        disp = m.group(1) or ""
        num = m.group(2)
        return f"${disp}\\mathbf{{{num}}}$"

    text = pattern1.sub(repl1, text)

    # $\displaystyle 1.0$ 또는 $1.0$
    pattern2 = re.compile(
        r"\$(\\displaystyle\s*)?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\$"
    )

    def repl2(m):
        disp = m.group(1) or ""
        num = m.group(2)
        return f"${disp}\\mathbf{{{num}}}$"

    text = pattern2.sub(repl2, text)

    return text


def apply_global_text_fixes(text: str) -> str:
    """
    모든 파일 공통 규칙 적용:
    1) 제목/축제목 안의 수식 bold 제거
    2) x/y축 눈금 숫자만 bold 처리
    """
    text = strip_all_math_bold_commands(text)
    text = demath_numeric_tick_labels(text)
    return text


def make_wrapper_tex(work_dir: Path, source_pgf_name: str, preamble: str):
    tex = rf"""\documentclass[border=0pt]{{standalone}}
\usepackage{{pgf}}
{preamble}

% ------------------------------------------------------------
% Force-disable bold in the rendered PGF.
% This removes bold from x/y tick labels, including left/right y-axes.
% ------------------------------------------------------------
\makeatletter
\renewcommand{{\bfseries}}{{\mdseries}}
\renewcommand{{\boldmath}}{{}}
\renewcommand{{\mathbf}}[1]{{#1}}
\renewcommand{{\boldsymbol}}[1]{{#1}}
\providecommand{{\bm}}[1]{{#1}}
\renewcommand{{\bm}}[1]{{#1}}
\makeatother

\begin{{document}}
\mdseries
\mathversion{{normal}}
\input{{{source_pgf_name}}}
\end{{document}}
"""
    tex_path = work_dir / "wrapper.tex"
    tex_path.write_text(tex, encoding="utf-8")
    return tex_path


def convert_one_pgf(pgf_path: Path, out_dir: Path, dpi: int = 300):
    pgf_path = pgf_path.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    work_dir = out_dir / ".pgf_convert" / pgf_path.stem
    work_dir.mkdir(parents=True, exist_ok=True)

    source_pgf = work_dir / "source.pgf"

    # 원본 PGF는 그대로 두고, 변환용 source.pgf만 수정
    text = pgf_path.read_text(encoding="utf-8", errors="replace")
    text = apply_global_text_fixes(text)
    source_pgf.write_text(text, encoding="utf-8")

    preamble = extract_matplotlib_preamble(source_pgf)
    preamble = fix_math_font_only(preamble)
    make_wrapper_tex(work_dir, "source.pgf", preamble)

    # 1. PGF -> PDF
    run(
        [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "wrapper.tex",
        ],
        cwd=work_dir,
    )

    pdf_path = work_dir / "wrapper.pdf"
    if not pdf_path.exists():
        raise RuntimeError(f"PDF 생성 실패: {pdf_path}")

    # 2. PDF -> PNG
    out_prefix = out_dir / pgf_path.stem

    run(
        [
            "pdftoppm",
            "-png",
            "-r",
            str(dpi),
            "-singlefile",
            str(pdf_path),
            str(out_prefix),
        ]
    )

    png_path = out_dir / f"{pgf_path.stem}.png"
    if not png_path.exists():
        raise RuntimeError(f"PNG 생성 실패: {png_path}")

    print(f"[OK] {pgf_path.name} -> {png_path}")
    return png_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert Matplotlib PGF to PNG while preserving PGF formatting."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="results/graphs",
        help="PGF file or directory. Default: results/graphs",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        default="results/graphs/png",
        help="Output directory. Default: results/graphs/png",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG DPI. Default: 300",
    )

    args = parser.parse_args()

    required_cmds = ["pdflatex", "pdftoppm"]
    if not all(check_command_exists(cmd) for cmd in required_cmds):
        print()
        print("필요 패키지 설치:")
        print(
            "sudo apt update && "
            "sudo apt install texlive-latex-base texlive-latex-extra "
            "texlive-fonts-recommended poppler-utils"
        )
        print()
        print("newtxtext/newtxmath 관련 에러가 나면 추가로:")
        print("sudo apt install texlive-fonts-extra")
        sys.exit(1)

    input_path = Path(args.input)

    if input_path.is_file():
        pgf_files = [input_path]
    elif input_path.is_dir():
        pgf_files = sorted(input_path.glob("*.pgf"))
    else:
        print(f"[ERROR] 입력 경로가 없음: {input_path}")
        sys.exit(1)

    if not pgf_files:
        print(f"[ERROR] PGF 파일을 찾지 못함: {input_path}")
        sys.exit(1)

    out_dir = Path(args.out_dir)

    for pgf in pgf_files:
        try:
            convert_one_pgf(pgf, out_dir, dpi=args.dpi)
        except subprocess.CalledProcessError:
            print(f"[FAIL] LaTeX 또는 PDF 변환 실패: {pgf}")
        except Exception as e:
            print(f"[FAIL] {pgf}: {e}")


if __name__ == "__main__":
    main()
