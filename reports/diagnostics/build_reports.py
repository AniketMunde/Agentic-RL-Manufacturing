"""Build integrated Markdown, complete inventory, evidence chapter and academic PDFs.

Uses preinstalled Python 3.12 ReportLab, pypdf and pypdfium2. No network/install.
All outputs are restricted to reports/.
"""
from pathlib import Path
import hashlib,html,json,re,subprocess,textwrap
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'reports'; E=R/'evidence'; AS=R/'assets'

def read_json(name):return json.loads((E/name).read_text(encoding='utf-8'))
inventory=read_json('repository_inventory.json')
tracked=set(subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0'))
rows=['# Complete repository file inventory','',
      'Application and local artifacts before report generation. `.git` internals and installed `.venv` packages are excluded from application inventory; their role is described in report 01. Existing IDE/cache files are included. Nothing listed here was modified.','',
      '| Path | Bytes | Lines | Tracked at HEAD |','| --- | --- | --- | --- |']
for row in inventory:
    rows.append(f"| `{row['path']}` | {row['bytes']} | {row.get('lines','-')} | {'yes' if row['path'] in tracked else 'no'} |")
rows+=['','## Source definitions and imports','']
for row in inventory:
    if 'definitions' not in row:continue
    rows+=['### '+row['path'],'','Imports: '+('; '.join('`'+v+'`' for v in row['imports']) or '(none)')+'.','',
           '| Definition | Lines |','| --- | --- |']
    rows.extend(f"| `{d['name']}` | {d['line']}-{d['end']} |" for d in row['definitions'])
    rows.append('')
(E/'REPOSITORY_INVENTORY.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')

commands=read_json('commands.json')
ledger='\n'.join(f"| `{x['command']}` | {x['exit_code']} | `{x['output']}` |" for x in commands)
evidence='''# 13. Evidence and validation log

## 13.1 Audit identity and evidence hierarchy

Audit date: 29 November 2026, Europe/Berlin. Local HEAD `ab62bdaacfe5fe227d92769b406758b987884f82`; Git status was clean at the first inspection. Once the authorized report directory was created, `?? reports/` was expected. There are 61 tracked files, including bytecode, plus seven ignored model/result artifacts protected by hashes. All 22 Python source files (2,368 physical lines), configuration, requirements, ignore rules, three tests, two experiment wrappers, local artifacts and four available commits were inspected. IDE/cache files were inventoried; package implementations were inspected selectively for relevant SB3 defaults/API behavior.

Evidence precedence is unchanged source and executed diagnostics, then artifact contents/metadata, then public documentation, then explicit interpretation/proposal. All source line references point to the local unchanged snapshot. Online README contents were read separately because no README exists in the local tree. Remote sources were not fetched into Git and no assumptions of identical remote source were made.

## 13.2 Exact substantive commands and outputs

All commands were run from `C:\\Users\\admin\\Desktop\\agentic-rl-manufacturing` unless the script itself specifies otherwise. The following subprocess commands were logged by the diagnostic runner; output files are under `reports/evidence/`.

| Command | Exit | Captured output |
| --- | --- | --- |
'''+ledger+'''

The parent PowerShell diagnostic invocations were:

```powershell
& 'C:\\Users\\admin\\AppData\\Local\\Programs\\Python\\Python310\\python.exe' -B reports/diagnostics/audit_repository.py 1> reports/diagnostic_stdout.txt 2> reports/diagnostic_stderr.txt
& 'C:\\Users\\admin\\AppData\\Local\\Programs\\Python\\Python313\\python.exe' -B reports/diagnostics/audit_repository.py --native 1> reports/diagnostic_native_stdout.txt 2> reports/diagnostic_native_stderr.txt
& 'C:\\Users\\admin\\AppData\\Local\\Programs\\Python\\Python313\\python.exe' -B reports/diagnostics/additional_checks.py 1> reports/additional_stdout.txt 2> reports/additional_stderr.txt
```

The first exited 1 at checkpoint deserialization after the successful tests and focused environment/controller probes. Its complete stdout/stderr is retained. The native run exited 0; it loaded the checkpoint, completed 20 paired-initial-state inference comparisons and caught/logged the unavailable HTTP TestClient. Two errors intentionally triggered by diagnostic probes are captured rather than treated as unexpected script crashes. The additional checks exited 0; they call API handlers directly, use a controller spy only for reporting assertions, compare A* with BFS and verify historical artifacts. They were repeated once after fixing diagnostic-only list aliasing/newline comparison; only the final structured follow-up output is authoritative. No second training/test campaign is implied.

Initial read-only discovery commands included `git status --short`, `git rev-parse HEAD`, `git remote -v`, `git ls-files`, `git log --all --date=iso --format='%h %ad %s' -25`, `git log --all --stat`, `git show ab62bda -- src/dashboard/dashboard.py`, `git ls-tree -r HEAD README.md` and `git log --all -- README.md`. The latter README queries returned no local file/history. `rg --files -g AGENTS.md -g '!node_modules' -g '!.git'` found no file (exit 1). `rg --files` with `.venv/.git/.idea/.pytest_cache/__pycache__` exclusions enumerated application files. `Get-Content` read every Python source/config/requirement file with one-based line numbers. Results CSVs and all report JSON evidence were read back. Model ZIP metadata was decoded and the native PPO was loaded without saving.

Python `-B -c` probes used `importlib.util.find_spec` and `importlib.metadata.version` for dependencies across the existing virtual environment and Python 3.10/3.12/3.13 installations. The venv was empty of application packages; Python 3.10 matched pinned core packages; Python 3.13 matched checkpoint packages; Python 3.12 supplied PDF generation/rendering. `where.exe python` and `where.exe pdftoppm` found none on PATH; `where.exe node` found Node; `where.exe dot` found no Graphviz. Listing the user home directory for ancestor instructions was access-denied; no application check depended on it and no permission escalation was needed. No dependency was installed.

The SB3 source inspection command was:

```powershell
& 'C:\\Users\\admin\\AppData\\Local\\Programs\\Python\\Python310\\python.exe' -B -c "import inspect;from stable_baselines3.common.buffers import RolloutBuffer;from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm; print(inspect.getsource(RolloutBuffer.compute_returns_and_advantage)); print(inspect.getsource(OnPolicyAlgorithm.collect_rollouts))" 1> reports/evidence/sb3_rollout_source.txt 2> reports/evidence/sb3_inspection_stderr.txt
```

It exited 0. Source confirms timeout terminal-observation bootstrapping and GAE. PNG result artifacts were visually inspected with the image viewer. PDFs use existing ReportLab and PDFium because Poppler is absent; PDF text/layout checks and rendered-page inspection are recorded by the quality-control script.

Document-generation iteration was confined to reports: the first math-rendering pass reported seven unsupported unbraced-expression errors (exit 0); explicit LaTeX braces resolved all eleven equations. The first PDF build then exited 1 because table-of-contents anchor IDs changed between layout passes. Resetting anchor IDs per pass resolved it. Subsequent builds succeeded. Page-flow/contents spacing was refined after visual inspection to remove unnecessarily sparse intermediate pages. These were document-generation defects, not changes to application behavior or test results.

Document-generation commands, all output confined to reports, are:

```powershell
& 'C:\\Users\\admin\\AppData\\Local\\Programs\\Python\\Python310\\python.exe' -B reports/diagnostics/render_math_assets.py
& 'C:\\Users\\admin\\AppData\\Local\\Programs\\Python\\Python312\\python.exe' -B reports/diagnostics/build_reports.py
& 'C:\\Users\\admin\\AppData\\Local\\Programs\\Python\\Python312\\python.exe' -B reports/diagnostics/quality_control.py
git status --short --untracked-files=all
```

## 13.3 Evidence file map

| Evidence | Supports |
| --- | --- |
| `repository_inventory.json`, `REPOSITORY_INVENTORY.md`, `tracked_inventory.txt` | Complete application/local-artifact inventory, imports, symbols and source spans |
| `git_history.txt`, `ignored_artifacts.txt` | Four local commits and exclusion of current artifacts |
| `runtime_versions.json`, `runtime_versions_native.json` | Separate test and artifact-native execution stacks |
| `pytest.txt`, `pytest.xml` | Six actual test outcomes and warning summary |
| `diagnostic_checks.json`, parent stdout/stderr | API/environment/controller checks and reproduced exceptions |
| `additional_checks.json` | Direct API/spy/timer/BFS/history verification |
| `checkpoint_archive.json`, `checkpoint_loaded.json` | Historical training stack, settings, network and optimizer |
| `existing_results_analysis.json` | Recomputed old metrics and NPY summaries |
| `seeded_checkpoint_diagnostic.json` | New inference-only diagnostic, all seeds/scenes/action counts |
| `sb3_rollout_source.txt` | Installed pinned SB3 GAE and rollout/timeout handling |
| `preservation_before.json`, `preservation_after.json`, `preservation_check.json` | All 68 original tracked/artifact hashes unchanged after diagnostics |
| `quality_control.json`, `generated_files.json`, `final_git_status.txt` | Final document checks, output inventory and reports-only Git changes |
| `pdf_qa/` | Rendered pages/contact sheets used for visual inspection |

## 13.4 Claim-to-evidence traceability

| Major claim | Direct support / epistemic status |
| --- | --- |
| Plans do not determine simulated tasks | Executor lines 105-136; environment reset lines 278-282; controlled invariance diagnostic. Verified |
| Observation aliases task/timer state | Environment observation lines 225-246; two explicit equal-observation probes. Verified |
| Carrying is partly observable | Active picked task adds dropoff channel, lines 238-242. Source-derived; not wholly absent |
| Dynamic probability is global per step | One random comparison at environment line 172; candidate generation lines 174-188. Source-derived |
| No learned world model | PPO-only training lines 85-99, actor/critic checkpoint, complete source inventory. Verified absence within inspected repository |
| Original PPO does not outperform A* | All three CSVs and recomputation. Descriptive result; not paired causal superiority proof |
| New PPO stalls/collides | Seeded diagnostic action counts and event metrics. Verified for one model, 20 scenes |
| Empty-path and zero-retry crashes | Tracebacks at rule_based line 79 and recovery line 69. Reproduced |
| Callback omits vector slots | Training lines 44-53 and synthetic four-slot input. Verified |
| Dashboard bypasses orchestrator | Imports/function body and headless loop instrumentation. Verified computation; browser UX untested |
| Recovery retries new scenes | Recovery lines 62-64 -> executor reset line 136. Source plus direct handler retry |
| Wrong API agent label | API restore line 234 before label line 236; direct spy with False override returns rl. Verified |
| Checkpoint stack mismatch | ZIP system_info versus requirements, pinned-load traceback and native successful load. Verified |
| Driving/world-model relevance is foundational | Comparison to absent state/dynamics/prediction/safety components and external literature. Explicit reasoned assessment |

## 13.5 External source verification

All cited paper metadata were checked on primary arXiv records; the report avoids unverified leaderboard figures. Report 06 provides exact titles/authors/years/links for eleven selected papers. Official SB3 2.3.2 documentation was checked separately from installed source and checkpoint SB3 2.8.0 evidence. Public ISO descriptions support only the conceptual standards discussion.

Simulator documentation and code-license pages were checked on official HighwayEnv, CommonRoad, SUMO, MetaDrive and CARLA sources, linked near claims in report 05. CommonRoad's JavaScript tool page and some older docs/GitLab URLs were inaccessible; official GitHub/getting-started sources supplied the narrower verified statements. A Windows guarantee for the entire CommonRoad ecosystem was not established. CARLA's legacy documentation redirected to the current UE5/1.0 guide; conflicting old requirements were not silently mixed. No simulator was locally installed or benchmarked.

The remote project README was assessed at its public main URL on the audit date, not treated as a local tracked file. No BMW internal system details, unpublished performance, exact job criteria or personal authorship claims were inferred from it. World Action Model terminology is explicitly nonuniform; the forward-model proposal is not presented as a completed joint WAM/VLA.

## 13.6 Quality-control gate and unresolved limits

The automated final gate validates all local source citations and line spans, required chapter names, 75 numbered questions, fenced blocks, chapter integration, PDF text/pages, mathematical-asset rendering and preservation hashes. Generated Mermaid is preserved in Markdown; the PDFs include compact vector summaries rather than screenshots of source code. Equations are rasterized at high resolution for reliable glyph rendering. A printed table of contents and PDF bookmarks support navigation.

Visual QA renders every PDF page, creates contact sheets, checks text/figure boundaries and inspects representative full pages for tables, equations, diagrams and Q&A. Machine checks cannot prove every research argument; claims were also reviewed against the unchanged source and actual logs. Final QC evidence states measured results, not a claim of universal correctness.

Remaining blockers/limits: native HTTP TestClient lacks httpx; no optional LLM invocation; no browser UI validation; no training reproduction; no driving-simulator installation or real hardware; no world-model implementation; no permission to fix source. These do not prevent completing this analysis/documentation task. Source defects remain deliberately unfixed and are prioritized for a separate approved development task.
'''
(R/'13_EVIDENCE_AND_VALIDATION_LOG.md').write_text(evidence,encoding='utf-8')

chapters=sorted(R.glob('[0-1][0-9]_*.md'))
assert len(chapters)==14
titles=[p.read_text(encoding='utf-8').splitlines()[0].removeprefix('# ') for p in chapters]
toc=['# Comprehensive Technical Report','',
     'Agentic Reinforcement Learning Framework for Adaptive Manufacturing Task Planning',
     '', 'Repository audit, autonomous-driving research alignment and BMW PhD interview preparation',
     '', '29 November 2026 | Local source: ab62bda | Evidence-based analysis; proposed work explicitly labeled.',
     '', '## Table of contents','']
for title in titles:
    slug=re.sub(r'[^a-z0-9 -]','',title.lower()).replace(' ','-')
    toc.append(f'- [{title}](#{slug})')
toc+=['','The chapters below form one integrated report. Source/module details, mathematical explanations, execution evidence, research protocol and interview answers have distinct roles; cross-references avoid reprinting entire analyses. For a compact speaking-focused version, use the separate interview study guide.','']
complete='\n'.join(toc)+'\n\n'+'\n\n'.join(p.read_text(encoding='utf-8') for p in chapters)
(R/'COMPLETE_TECHNICAL_REPORT.md').write_text(complete,encoding='utf-8')

from reportlab.platypus import (BaseDocTemplate,Frame,PageTemplate,Paragraph,Spacer,PageBreak,CondPageBreak,Table,TableStyle,Image,Preformatted,Flowable,KeepTogether)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import stringWidth

FONTDIR=Path('C:/Windows/Fonts')
for face,filename in [('Body','arial.ttf'),('BodyBold','arialbd.ttf'),('BodyItalic','ariali.ttf')]:
    pdfmetrics.registerFont(TTFont(face,str(FONTDIR/filename)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='BodyItalic',boldItalic='BodyBold')
INK=colors.HexColor('#19334b');ACC=colors.HexColor('#286b83');LIGHT=colors.HexColor('#eaf0f4');GRAY=colors.HexColor('#52616b')
W,H=A4;M=46;TW=W-2*M
styles={
 'body':ParagraphStyle('body',fontName='Body',fontSize=9.2,leading=13.2,textColor=INK,spaceAfter=7,splitLongWords=True),
 'h1':ParagraphStyle('h1',fontName='BodyBold',fontSize=18,leading=23,textColor=INK,spaceBefore=0,spaceAfter=14,keepWithNext=True),
 'h2':ParagraphStyle('h2',fontName='BodyBold',fontSize=12,leading=16,textColor=ACC,spaceBefore=13,spaceAfter=7,keepWithNext=True),
 'h3':ParagraphStyle('h3',fontName='BodyBold',fontSize=10.2,leading=14,textColor=INK,spaceBefore=10,spaceAfter=5,keepWithNext=True),
 'small':ParagraphStyle('small',fontName='Body',fontSize=7.4,leading=10,textColor=INK,spaceAfter=0,splitLongWords=True),
 'caption':ParagraphStyle('caption',fontName='BodyItalic',fontSize=8,leading=11,textColor=GRAY,spaceAfter=8),
 'code':ParagraphStyle('code',fontName='Courier',fontSize=7.1,leading=9.2,textColor=INK,backColor=LIGHT,borderPadding=7,spaceBefore=5,spaceAfter=8),
}

def inline(text):
    token_re=r'(`[^`]+`|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*)'
    parts=[]
    for t in re.split(token_re,text):
        if t.startswith('`') and t.endswith('`'):
            parts.append('<font name="Courier" size="8">'+html.escape(t[1:-1])+'</font>')
        elif t.startswith('**') and t.endswith('**'):
            parts.append('<b>'+html.escape(t[2:-2])+'</b>')
        elif re.match(r'^\[.*\]\(.*\)$',t):
            label,url=re.match(r'^\[(.*)\]\((.*)\)$',t).groups()
            # Keep web links live; local report links are readable labels.
            parts.append('<link href="'+html.escape(url,quote=True)+'" color="#286b83">'+html.escape(label)+'</link>' if url.startswith('http') else html.escape(label))
        else:parts.append(html.escape(t))
    return ''.join(parts)

class Diagram(Flowable):
    """Compact vector summary corresponding to each full Mermaid source."""
    def __init__(self,rows,note):
        Flowable.__init__(self);self.rows=rows;self.note=note;self.width=TW;self.height=54*len(rows)+33
    def draw(self):
        c=self.canv
        y=self.height-36
        for row in self.rows:
            n=len(row);gap=15;bw=(TW-gap*(n-1))/n;bh=35
            for j,label in enumerate(row):
                x=j*(bw+gap)
                c.setFillColor(LIGHT);c.setStrokeColor(ACC);c.roundRect(x,y,bw,bh,5,fill=1,stroke=1)
                lines=textwrap.wrap(label,width=max(12,int(bw/4.2)))
                c.setFillColor(INK);c.setFont('BodyBold',7.7)
                for k,line in enumerate(lines[:3]):c.drawCentredString(x+bw/2,y+bh/2+3-(k-(len(lines)-1)/2)*9,line)
                if j<n-1:
                    ax=x+bw;ay=y+bh/2;c.setStrokeColor(ACC);c.line(ax+2,ay,ax+gap-2,ay)
                    c.line(ax+gap-2,ay,ax+gap-6,ay+3);c.line(ax+gap-2,ay,ax+gap-6,ay-3)
            y-=54
        c.setFillColor(GRAY);c.setFont('BodyItalic',7)
        for i,line in enumerate(textwrap.wrap(self.note,112)):
            c.drawString(0,12-i*9,line)

def diagram_for(code):
    if 'CFG[' in code:return Diagram([
        ['YAML / training CLI','4 serial vector envs','PPO training','Saved checkpoint'],
        ['HTTP command','Orchestration','PPO or A*','Environment + metrics'],
        ['Streamlit controls','Separate local loop','PPO or A*','Own env + action log']],
        'Actual dependencies. Planner output does not set environment tasks. Streamlit does not call the API/orchestrator.')
    if 'CLI[' in code:return Diagram([
        ['Load configuration','4 environment instances','Collect sampled rollout','GAE + PPO updates'],
        ['Repeat collection','Callback: env zero only','Final checkpoint','Reward NPY + curve']],
        'Training source workflow; not executed by this audit. PPO updates and collection repeat until the requested budget is reached.')
    if 'sequenceDiagram' in code:return Diagram([
        ['User / API command','Planner parses','Executor ignores plan','Reset random scene'],
        ['Observation','Controller action','Environment step','Accumulate metrics'],
        ['Loop until done/cap','Evaluator aggregates','Optional fresh retry','Return JSON']],
        'Inference sequence summary. The full participant-by-participant sequence is preserved as Mermaid in the Markdown report.')
    if 'CMD[' in code:return Diagram([
        ['Command','Planner','Plan dictionaries','Executor (plan unused)'],
        ['Executor result','Evaluator','Success check','Optional recovery']],
        'Sequential software orchestration, not multi-agent RL. Recovery calls the same planner and executor again.')
    if 'TRY[' in code:return Diagram([
        ['Failed episode','Recovery allowed?','Parse same command','Reset entire scene'],
        ['Retry execution','Success: attach result','Else retry budget','Return last attempt']],
        'A successful original episode returns directly. Exceptions are not caught by this recovery path; no same-scene repair occurs.')
    if 'H[HTTP' in code:return Diagram([
        ['HTTP client','FastAPI','Orchestrator / executor','Shared backend env'],
        ['Streamlit controls','Display parsed plan','Separate rollout loop','Fresh UI env']],
        'Two separate pipelines. No HTTP/backend link exists in the Streamlit simulation. Action logs reflect its own controller.')
    if 'S[Camera' in code:return Diagram([
        ['Sensors + fusion','Perception / tracking','Occupancy + prediction','Behavior planning'],
        ['Localization + maps','Route context','Trajectory planning','Vehicle control'],
        ['Actual world feedback','New measurements','Runtime safety monitor','Constraint / fallback']],
        'Conceptual driving architecture, not a BMW internal design or implemented feature of the repository.')
    if 'DATA[' in code:return Diagram([
        ['Mixed-policy data','Train encoder/dynamics','Model + uncertainty','Candidate sequences'],
        ['Actual observation','Encode / belief update','Predict + score futures','Constraint / fallback'],
        ['Choose first action','Execute in true env','Observe and log error','Replan from reality']],
        'Proposed extension only. Learned futures guide action selection; every execution step returns to actual observation.')
    return Diagram([['See full Mermaid diagram in Markdown']], 'Diagram source retained in editable report.')

math_manifest=json.loads((AS/'math_manifest.json').read_text(encoding='utf-8'))
def parse_markdown(text,chapter_breaks=True):
    lines=text.splitlines();story=[];i=0;paragraph=[]
    def flush():
        if paragraph:story.append(Paragraph(inline(' '.join(paragraph)),styles['body']));paragraph.clear()
    while i<len(lines):
        line=lines[i];s=line.strip()
        if not s:flush();i+=1;continue
        if s.startswith('```'):
            flush();lang=s[3:];i+=1;code=[]
            while i<len(lines) and not lines[i].strip().startswith('```'):code.append(lines[i]);i+=1
            if lang=='mermaid':story.extend([diagram_for('\n'.join(code)),Spacer(1,9)])
            else:
                wrapped=[]
                for l in code:wrapped.extend(textwrap.wrap(l,width=107,replace_whitespace=False,drop_whitespace=False) or [''])
                # Line-based chunks can split cleanly over pages.
                for j in range(0,len(wrapped),32):story.append(Preformatted('\n'.join(wrapped[j:j+32]),styles['code']))
            i+=1;continue
        if s=='\\[':
            flush();i+=1;expr=[]
            while i<len(lines) and lines[i].strip()!='\\]':expr.append(lines[i]);i+=1
            formula='\n'+'\n'.join(expr)+'\n'
            filename=math_manifest.get(formula)
            if filename is None:
                # Match whitespace-preserving formula keys defensively.
                filename=next((v for k,v in math_manifest.items() if k.strip()=='\n'.join(expr).strip()),None)
            if filename:
                from PIL import Image as PILImage
                w,h=PILImage.open(AS/filename).size;dw=min(TW,w*72/220);dh=h*dw/w
                picture=Image(str(AS/filename),width=dw,height=dh);picture.hAlign='LEFT';story.extend([Spacer(1,5),picture,Spacer(1,9)])
            else:raise RuntimeError('Missing rendered equation: '+str(expr))
            i+=1;continue
        image_match=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',s)
        if image_match:
            flush();caption,target=image_match.groups()
            from PIL import Image as PILImage
            image_path=(R/target).resolve();w,h=PILImage.open(image_path).size
            dw=min(TW,370);picture=Image(str(image_path),width=dw,height=h*dw/w)
            story.extend([picture,Paragraph(inline(caption),styles['caption'])]);i+=1;continue
        if s.startswith('#'):
            flush();m=re.match(r'^(#{1,3})\s+(.+)',s)
            if m:
                level=len(m[1]);heading=m[2]
                if level==1 and chapter_breaks and story:story.append(PageBreak())
                p=Paragraph(inline(heading),styles['h'+str(level)])
                p._toc_level=level-1;p._heading_text=heading
                story.append(p)
            else:story.append(Paragraph(inline(s),styles['body']))
            i+=1;continue
        if s.startswith('|'):
            flush();table=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                parts=[p.strip() for p in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',p) for p in parts):table.append(parts)
                i+=1
            n=max(map(len,table));table=[r+['']*(n-len(r)) for r in table]
            if n==2:widths=[TW*.32,TW*.68]
            elif n==3:widths=[TW*.26,TW*.22,TW*.52]
            elif n==4:widths=[TW*.20,TW*.28,TW*.28,TW*.24]
            else:widths=[TW/n]*n
            header_style=ParagraphStyle('thead',parent=styles['small'],textColor=colors.white,fontName='BodyBold')
            cell_data=[[Paragraph(inline(v),header_style if idx==0 else styles['small']) for v in row] for idx,row in enumerate(table)]
            t=Table(cell_data,colWidths=widths,repeatRows=1,hAlign='LEFT',splitByRow=1,splitInRow=1)
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),INK),('TEXTCOLOR',(0,0),(-1,0),colors.white),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),('LINEBELOW',(0,0),(-1,0),.8,ACC),
                ('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#cdd8df'))]))
            story.extend([t,Spacer(1,9)]);continue
        if re.match(r'^([-*]|\d+\.)\s+',s):
            flush();story.append(Paragraph(inline(s),styles['body']));i+=1;continue
        paragraph.append(s);i+=1
    flush();return story

class ReportDoc(BaseDocTemplate):
    def __init__(self,path,title):
        BaseDocTemplate.__init__(self,str(path),pagesize=A4,leftMargin=M,rightMargin=M,topMargin=49,bottomMargin=47,
                                 title=title,author='Repository technical audit',subject='Evidence-based research and interview preparation')
        self.shorttitle=title;self.heading_serial=0
        frame=Frame(M,47,TW,H-96,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates(PageTemplate(id='report',frames=[frame],onPage=self.decorate))
    def beforeDocument(self):
        self.heading_serial=0
    def decorate(self,c,doc):
        if doc.page==1:return
        c.saveState();c.setStrokeColor(ACC);c.setLineWidth(.6);c.line(M,H-32,W-M,H-32)
        c.setFont('Body',7);c.setFillColor(GRAY)
        c.drawString(M,H-24,self.shorttitle);c.drawRightString(W-M,27,str(doc.page))
        c.drawString(M,27,'29 November 2026 | ab62bda | Repository evidence and clearly labeled proposals')
        c.restoreState()
    def afterFlowable(self,f):
        if hasattr(f,'_heading_text'):
            self.heading_serial+=1;key='h'+str(self.heading_serial)
            self.canv.bookmarkPage(key);self.canv.addOutlineEntry(f._heading_text,key,level=f._toc_level if f._toc_level<2 else 1,closed=False)
            if f._toc_level<=1:self.notify('TOCEntry',(f._toc_level,html.escape(f._heading_text),self.page,key))

def make_pdf(filename,title,subtitle,selected):
    doc=ReportDoc(R/filename,title)
    story=[Spacer(1,75),Paragraph('TECHNICAL RESEARCH REPORT',ParagraphStyle('eyebrow',fontName='BodyBold',fontSize=10,leading=15,textColor=ACC)),
      Spacer(1,20),Paragraph(title,ParagraphStyle('cover',fontName='BodyBold',fontSize=29,leading=36,textColor=INK)),Spacer(1,18),
      Paragraph(subtitle,ParagraphStyle('sub',fontName='Body',fontSize=14,leading=21,textColor=GRAY)),Spacer(1,35),
      Paragraph('Agentic Reinforcement Learning Framework for Adaptive Manufacturing Task Planning',styles['h2']),
      Paragraph('29 November 2026<br/>Local source commit ab62bda<br/>Evidence-based audit and proposed autonomous-driving research extension',styles['body']),Spacer(1,25),
      Paragraph('Evidence boundary',styles['h3']),Paragraph('No application source changes, model retraining or original-result overwrites. World-model and driving extensions are proposals. Six existing tests passed; targeted diagnostics also reproduced material defects.',styles['body']),
      PageBreak(),Paragraph('Table of contents',styles['h1'])]
    toc=TableOfContents();toc.levelStyles=[ParagraphStyle('toc1',fontName='BodyBold',fontSize=9,leading=12,spaceBefore=6,textColor=INK),
        ParagraphStyle('toc2',fontName='Body',fontSize=8,leading=10,leftIndent=12,textColor=GRAY)]
    story+=[toc,PageBreak()]
    for idx,path in enumerate(selected):
        if idx:story.extend([Spacer(1,15),CondPageBreak(410)])
        story+=parse_markdown(path.read_text(encoding='utf-8'),chapter_breaks=False)
    doc.multiBuild(story)

make_pdf('COMPLETE_TECHNICAL_REPORT.pdf','Repository Audit and Research Alignment',
         'Full technical reference, experimental evidence and autonomous-driving research preparation',chapters)
study=[chapters[i] for i in [0,3,5,6,7,8,9,10,11,12]]
make_pdf('BMW_INTERVIEW_STUDY_GUIDE.pdf','BMW PhD Interview Study Guide',
         'Spoken project explanations, 75 questions and a defensible World Action Model research direction',study)
print('Built',len(chapters),'chapters;',len(complete.split()),'integrated words; two PDFs.')
