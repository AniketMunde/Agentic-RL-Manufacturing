"""Read-only source preservation + generated-document validation and PDF rendering."""
from pathlib import Path
import hashlib,json,re,subprocess,xml.etree.ElementTree as ET
from collections import Counter
from pypdf import PdfReader
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'reports';E=R/'evidence';Q=R/'pdf_qa';Q.mkdir(exist_ok=True)
before=json.loads((E/'preservation_before.json').read_text())
changed=[p for p,v in before.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=v['sha256']]
chapters=sorted(R.glob('[0-1][0-9]_*.md'))
citations=[];bad=[];fences=[];table_issues=[];links=[]
source_paths=[ROOT/p for p in before if p.endswith(('.py','.yaml','.txt'))]
for path in chapters:
    content=path.read_text(encoding='utf-8')
    if content.count('```')%2:fences.append(path.name)
    # Validate fully qualified existing application citations, including span endpoints.
    for match in re.finditer(r'((?:src|experiments)/[\w/]+\.py|config\.yaml|requirements\.txt):(\d+)(?:-(\d+))?',content):
        p,start,end=match.groups();p=ROOT/p;start=int(start);end=int(end or start)
        count=len(p.read_text(encoding='utf-8').splitlines()) if p.exists() else 0
        row=dict(report=path.name,path=str(p.relative_to(ROOT)),start=start,end=end,lines=count)
        citations.append(row)
        if not (1<=start<=end<=count):bad.append(row)
    # Validate abbreviated filename:line references when uniquely identifying a real source file.
    for match in re.finditer(r'(?<![/\w])([a-z_]+\.py):(\d+)(?:-(\d+))?',content):
        name,start,end=match.groups();candidates=[p for p in source_paths if p.name==name]
        if len(candidates)==1:
            count=len(candidates[0].read_text(encoding='utf-8').splitlines())
            if not (1<=int(start)<=int(end or start)<=count):bad.append(dict(report=path.name,filename=name,start=start,end=end))
    table=[]
    for line in content.splitlines()+['']:
        if line.startswith('|'):table.append(len(line.strip().strip('|').split('|')))
        elif table:
            if len(set(table))>1:table_issues.append(dict(report=path.name,columns=table))
            table=[]
    links+=re.findall(r'https://[^\s)\]>]+',content)
qa_text=(R/'10_TECHNICAL_INTERVIEW_QUESTIONS_AND_ANSWERS.md').read_text(encoding='utf-8')
questions=[int(n) for n in re.findall(r'^### Q(\d+)\.',qa_text,re.M)]
complete=(R/'COMPLETE_TECHNICAL_REPORT.md').read_text(encoding='utf-8')
integration=[p.name for p in chapters if p.read_text(encoding='utf-8') not in complete]
suite=ET.parse(E/'pytest.xml').getroot().find('testsuite')
pdfs={}
for filename in ['COMPLETE_TECHNICAL_REPORT.pdf','BMW_INTERVIEW_STUDY_GUIDE.pdf']:
    path=R/filename;reader=PdfReader(path);texts=[p.extract_text() or '' for p in reader.pages]
    text='\n'.join(texts);bad_chars=[];edge_chars=[]
    with pdfplumber.open(path) as pdf:
        for page_num,page in enumerate(pdf.pages,1):
            for ch in page.chars:
                if ch['x0']<0 or ch['x1']>page.width+.5 or ch['top']<0 or ch['bottom']>page.height+.5:
                    bad_chars.append(dict(page=page_num,text=ch['text'],x0=ch['x0'],x1=ch['x1'],top=ch['top'],bottom=ch['bottom']))
                if ch['text'].strip() and (ch['x0']<44 or ch['x1']>page.width-44):
                    edge_chars.append(dict(page=page_num,text=ch['text'],x0=ch['x0'],x1=ch['x1']))
    doc=pdfium.PdfDocument(path);thumbs=[]
    prefix='full' if filename.startswith('COMPLETE') else 'study'
    for n,page in enumerate(doc):
        img=page.render(scale=1.3).to_pil().convert('RGB')
        img.save(Q/f'{prefix}_{n+1:03}.png')
        thumb=ImageOps.contain(img,(300,425));tile=Image.new('RGB',(320,455),'#dfe7ed')
        tile.paste(thumb,((320-thumb.width)//2,20));ImageDraw.Draw(tile).text((12,438),f'{prefix} page {n+1}',fill='#17324d');thumbs.append(tile)
    for i in range(0,len(thumbs),12):
        sheet=Image.new('RGB',(960,1820),'white')
        for j,tile in enumerate(thumbs[i:i+12]):sheet.paste(tile,((j%3)*320,(j//3)*455))
        sheet.save(Q/f'{prefix}_contact_{i//12+1:02}.jpg',quality=90)
    # Remove only obsolete previews produced by earlier report builds, within this exact QA directory.
    for old in Q.iterdir():
        m=re.fullmatch(prefix+r'_(\d+)\.png',old.name)
        contact=re.fullmatch(prefix+r'_contact_(\d+)\.jpg',old.name)
        if old.parent.resolve()==Q.resolve() and ((m and int(m[1])>len(doc)) or (contact and int(contact[1])>(len(doc)+11)//12)):
            old.unlink()
    pdfs[filename]=dict(pages=len(reader.pages),bytes=path.stat().st_size,extracted_words=len(text.split()),
        empty_pages=[i+1 for i,t in enumerate(texts) if not t.strip()],characters_outside_page=bad_chars,
        characters_outside_body_margin=edge_chars,missing_questions=[i for i in range(1,76) if f'Q{i:02}.' not in text],
        bookmark_count=len(reader.outline),rendered_pages=len(doc))
    (E/(prefix+'_pdf_text.txt')).write_text(text,encoding='utf-8')
status=subprocess.check_output(['git','status','--short','--untracked-files=all'],cwd=ROOT).decode()
(E/'final_git_status.txt').write_text(status,encoding='utf-8')
nonreport=[l for l in status.splitlines() if l and not l[3:].replace('\\','/').startswith('reports/')]
summary=dict(source_files_checked=len(before),changed_original_files=changed,chapters=len(chapters),
    validated_source_citations=len(citations),invalid_source_citations=bad,unbalanced_fences=fences,table_column_issues=table_issues,
    questions=len(questions),question_sequence_correct=questions==list(range(1,76)),integration_missing=integration,
    math_errors=json.loads((R/'assets/math_errors.json').read_text()),external_urls=sorted(set(links)),
    existing_tests=dict(tests=suite.attrib['tests'],failures=suite.attrib['failures'],errors=suite.attrib['errors'],skipped=suite.attrib['skipped']),
    pdfs=pdfs,nonreport_git_changes=nonreport)
(E/'source_citation_validation.json').write_text(json.dumps(citations,indent=2),encoding='utf-8')
(E/'quality_control.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
generated=[]
for p in sorted(R.rglob('*')):
    if p.is_file():generated.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size))
(E/'generated_files.json').write_text(json.dumps(generated,indent=2),encoding='utf-8')
compact={k:v for k,v in summary.items() if k not in ['external_urls','pdfs']}
compact['pdfs']={k:{field:value for field,value in v.items() if field!='characters_outside_body_margin'} for k,v in pdfs.items()}
print(json.dumps(compact,indent=2))
if changed or bad or fences or table_issues or integration or nonreport or not summary['question_sequence_correct'] or summary['math_errors']:
    raise SystemExit('QUALITY CHECK FAILED')
if any(v['characters_outside_page'] or v['missing_questions'] or v['empty_pages'] for v in pdfs.values()):
    raise SystemExit('PDF CHECK FAILED')
