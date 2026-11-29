"""Render report equations using existing matplotlib; no package installation."""
from pathlib import Path
import hashlib,json,re
import matplotlib
matplotlib.use('Agg')
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[2]
assets=ROOT/'reports/assets'; assets.mkdir(exist_ok=True)
manifest={};errors=[]
for path in sorted((ROOT/'reports').glob('[0-1][0-9]_*.md')):
    for formula in re.findall(r'\\\[(.*?)\\\]',path.read_text(encoding='utf-8'),re.S):
        key=hashlib.sha256(formula.encode()).hexdigest()[:16]
        expr=' '.join(formula.split()).replace(r'\mathbf1',r'\mathbf{1}')
        # MathText needs explicit braces around named operators; report sources already use them.
        try:
            math_to_image('$'+expr+'$',str(assets/(key+'.png')),prop=FontProperties(size=12),dpi=220,format='png',color='#17324d')
            manifest[formula]=key+'.png'
        except Exception as exc:errors.append(dict(source=path.name,formula=formula,error=str(exc)))
(assets/'math_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(assets/'math_errors.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
print('Equations rendered:',len(manifest),'errors:',len(errors))
for error in errors: print(error)
