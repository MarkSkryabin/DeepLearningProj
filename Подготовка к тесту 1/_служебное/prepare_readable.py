from pathlib import Path
import re, json

base = Path(__file__).resolve().parents[1]
source = (base / 'Конспект.md').read_text(encoding='utf-8')
equations = re.findall(r'\\\[([\s\S]*?)\\\]', source)
readable = [
    'θ_new = θ_old − η · ∇θ L',
    'X: (B, d)     W: (h, d)     b: (h,)\nZ = X @ Wᵀ + b\nZ: (B, h)',
    'W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)',
    '∂L/∂X = G @ W\n∂L/∂W = Gᵀ @ X\n∂L/∂b = сумма строк G',
    'p[k] = exp(z[k]) / сумма exp(z[j]) по всем классам j',
    'μ[j] = сумма x[n, j] по объектам n / B\nv[j] = сумма (x[n, j] − μ[j])² по объектам n / B',
    'x_norm[n, j] = (x[n, j] − μ[j]) / √(v[j] + ε)\ny[n, j] = γ[j] · x_norm[n, j] + β[j]',
    'm[i] = 0 с вероятностью p; иначе m[i] = 1\ntrain: y[i] = m[i] · x[i] / (1 − p)\neval:  y[i] = x[i]',
]
assert len(equations) == len(readable), len(equations)
doc_source = source
for i,(latex,plain) in enumerate(zip(equations,readable)):
    exact = '\\[' + latex + '\\]'
    source = source.replace(exact, '```text\n' + plain + '\n```', 1)
    doc_source = doc_source.replace(exact, f'[[EQ:{i}]]', 1)
source = source.replace('σ(x)=1/(1+e^(−x))','σ(x) = 1 / (1 + exp(−x))')
source = source.replace('(1/4)^10', '(1/4)¹⁰')
intro = '''## Как читать обозначения

Формулы записаны обычным текстом, чтобы они читались в любом просмотрщике Markdown.

- `B` — число объектов в батче; `d` — число входных признаков; `h` — число выходных признаков.
- `@` — матричное умножение; `·` — умножение чисел; `Wᵀ` — транспонированная матрица W.
- `∂L/∂w` — производная ошибки L по параметру w; `∇θ L` — градиент по всем параметрам θ.
- `η` — скорость обучения; `μ` — среднее; `v` — дисперсия; `ε` — малая положительная константа.
- `γ` — обучаемый масштаб; `β` — обучаемый сдвиг; `exp(x)` означает e в степени x.
- `x[n, j]` — признак j объекта n; `x_norm` — нормализованное значение.

'''
source = source.replace('## Как заниматься сегодня', intro + '## Как заниматься сегодня',1)
doc_source = doc_source.replace('## Как заниматься сегодня', intro.replace('Формулы записаны обычным текстом, чтобы они читались в любом просмотрщике Markdown.', 'Ниже приведены обозначения для формул и примеров.') + '## Как заниматься сегодня',1)
(base / 'Конспект.md').write_text(source,encoding='utf-8')
(Path(__file__).parent / 'docx-source.md').write_text(doc_source,encoding='utf-8')
# Split long equations into separate display lines for an A4 page.
equations[1] = r'X\in\mathbb{R}^{B\times d},\quad W\in\mathbb{R}^{h\times d},\quad b\in\mathbb{R}^{h},\qquad Z=XW^T+b'
equations[3] = r'\frac{\partial L}{\partial X}=GW,\qquad \frac{\partial L}{\partial W}=G^TX,\qquad \frac{\partial L}{\partial b}=\sum_{n=1}^B G_{n,:}'
equations[7] = r'\begin{aligned}m_i&\sim\operatorname{Bernoulli}(1-p)\\y_i^{\mathrm{train}}&=\frac{m_ix_i}{1-p},\qquad y_i^{\mathrm{eval}}=x_i\end{aligned}'
extra = [r'\sigma(x)=\frac{1}{1+e^{-x}}', r'\sigma^{\prime}(x)=\sigma(x)(1-\sigma(x))',r'\tanh(x)',r'1-\tanh^2(x)',r'\max(0,x)',r'0\ (x<0),\quad 1\ (x>0)',r'\begin{cases}x,&x\geq0\\\alpha x,&x<0\end{cases}',r'1\ (x>0),\quad\alpha\ (x<0)',r'x\Phi(x)',r'\Phi(x)+x\varphi(x)']
(Path(__file__).parent / 'equations.json').write_text(json.dumps(equations+extra,ensure_ascii=False),encoding='utf-8')
print('Replaced',len(equations),'LaTeX blocks; saved DOCX source and equation data.')
