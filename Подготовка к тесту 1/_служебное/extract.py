import pathlib, json, re
from pypdf import PdfReader
out = pathlib.Path(__file__).parent
for p in pathlib.Path('Лекции').glob('*.pdf'):
    if p.name.startswith(('I.', 'II.')):
        reader = PdfReader(p)
        text = '\n\n'.join(f'PAGE {i+1}\n{page.extract_text()}' for i,page in enumerate(reader.pages))
        (out / (p.stem+'.txt')).write_text(text, encoding='utf-8')
        print(p, len(reader.pages), 'pages')
for p in pathlib.Path('Семинары').glob('*.ipynb'):
    if '1.' in p.name or '2_' in p.name:
        cells=[]
        for i,c in enumerate(json.loads(p.read_text(encoding='utf-8'))['cells']):
            s=c['source'] if isinstance(c['source'],str) else ''.join(c['source'])
            s=re.sub(r'data:image/[^\s"<>]+', '[image]', s)
            cells.append(f'CELL {i} {c["cell_type"]}\n{s}')
        (out/(p.stem+'.txt')).write_text('\n\n'.join(cells),encoding='utf-8')
        print(p, len(cells), 'cells')
