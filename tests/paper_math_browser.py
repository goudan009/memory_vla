"""Browser check for offline formula presentation (Python Playwright + Chromium).

Run: PAPER_TEST_CHROMIUM=/path/to/chromium python tests/paper_math_browser.py
No Workbench process or network connection is needed.
"""
import os
from pathlib import Path
import re

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "workbench/ui"


SAMPLE_MANUSCRIPT = r"""# 样板数学公式测试稿

## I. 符号与公式

末端速度满足 $v_e = J_e(q)\dot{q}$，且位置误差界为 $\|e_p\|_2 \le \epsilon_p$，时间步长取 $\Delta t = \frac{1}{30}$。

$$
\min_{\Delta q} \frac{1}{2} \| J_e(q)\Delta q - \Delta x_e \|_2^2 + \lambda \|\Delta q\|_2^2 \tag{1}
$$

局部可行性裕度定义为 $m_d(q) = \min_i \frac{v_{\max,i}}{|w_i(q)| + \varepsilon}$。

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{FM}} + \alpha \mathcal{L}_{\mathrm{FK}} \tag{2}
$$
"""


def formulas():
    source = SAMPLE_MANUSCRIPT
    display = re.findall(r"^\$\$[^\S\n]*\n(.*?)^\$\$[^\S\n]*$", source, re.M | re.S)
    prose = re.sub(r"^\$\$[^\S\n]*\n.*?^\$\$[^\S\n]*$", "", source, flags=re.M | re.S)
    inline = re.findall(r"(?<![\\$])\$([^$\n]+?)(?<!\\)\$(?!\$)", prose)
    assert display and inline, "Expected sample manuscript formula coverage"
    return [[value, True] for value in display] + [[value, False] for value in inline]


def main():
    with sync_playwright() as playwright:
        executable = os.environ.get("PAPER_TEST_CHROMIUM")
        args = ["--no-sandbox", "--disable-dev-shm-usage"]
        if executable:
            args += ["--single-process", "--no-zygote", "--in-process-gpu"]
        browser = playwright.chromium.launch(executable_path=executable, args=args)
        page = browser.new_page()
        network = []
        page.route("**/*", lambda route: (network.append(route.request.url), route.abort()))
        page.set_content("<!doctype html><title>Math check</title><main></main>")
        page.add_script_tag(path=str(UI / "paper_katex_v0191.js"))
        page.add_script_tag(path=str(UI / "paper_math.js"))
        result = page.evaluate(r"""(samples) => {
            const wrapper = document.querySelector('main');
            const render = paperMath.createRenderer();
            const mathNS = 'http://www.w3.org/1998/Math/MathML';
            const checks = samples.map(([tex, display]) => {
                const node = render(tex, display);
                wrapper.append(node);
                const math = node.getElementsByTagNameNS(mathNS, 'math')[0];
                return {
                    source: tex,
                    native: !!math && math.getBoundingClientRect().height > 5,
                    display: display === (math?.getAttribute('display') === 'block'),
                    displayWanted: display,
                };
            });
            const link = render(String.raw`\href{https://example.invalid/}{citation}`);
            const media = render(String.raw`\includegraphics{https://example.invalid/image.svg}`);
            wrapper.append(link, media);
            const invalidTex = String.raw`\frac{`;
            const invalid = render(invalidTex);
            const large = render('x'.repeat(4097));
            const budgeted = paperMath.createRenderer();
            let successful = 0;
            for (let i = 0; i < 801; i++) {
                if (!budgeted('x').classList.contains('paper-formula-fallback')) successful++;
            }
            return {
                version: katex.version,
                failed: checks.filter(x => !x.native || !x.display),
                counts: [checks.filter(x => x.displayWanted).length, checks.filter(x => !x.displayWanted).length],
                unsafeNodes: wrapper.querySelectorAll('img,a[href],[src],[href]').length,
                fallback: invalid.textContent === invalidTex && invalid.classList.contains('paper-formula-fallback'),
                bounded: large.classList.contains('paper-formula-fallback') && successful === 800,
                hasMathStructure: !!wrapper.querySelector('mfrac') && !!wrapper.querySelector('msub'),
                annotationCopies: wrapper.querySelectorAll('annotation').length,
                numberedEquation: wrapper.querySelector('math[display="block"]').textContent.endsWith('(1)'),
            };
        }""", formulas())
        assert result["version"] == "0.19.1"
        assert not result["failed"], result["failed"]
        assert result["unsafeNodes"] == 0 and not network, (result, network)
        assert result["fallback"] and result["bounded"] and result["hasMathStructure"], result
        assert result["numberedEquation"] and result["annotationCopies"] == 0, result
        print(f"KaTeX {result['version']}: {result['counts'][0]} display + "
              f"{result['counts'][1]} inline manuscript formulas; local-only; safe limited fallback")
        browser.close()


if __name__ == "__main__":
    main()
