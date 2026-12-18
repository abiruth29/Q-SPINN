"""Convert docs/paper/paper_draft.md to paper_draft.tex + references.bib (run from the repository root).
Handles only the Markdown patterns used in that file."""
import re
s=open('docs/paper/paper_draft.md',encoding='utf-8').read().replace('\r','')
body,refs=s.split('\n## References\n')
abstract=body.split('## Abstract\n')[1].split('**Keywords:**')[0].strip()
kw=body.split('**Keywords:**')[1].split('\n---')[0].strip()
main=body[body.index('## 1. Introduction'):]
# ---------- bibliography
def asc(x): return x.replace('ü','u')
bib=[];keys={}
for e in re.split(r'\n- ',refs)[1:]:
    e=' '.join(e.split()); m=re.match(r'(.*?) \((\d{4})\)\. (.*)',e); au,yr,rest=m.groups()
    note='record confirmed; text not opened' if '[CITE?]' in rest else ''
    rest=re.sub(r' ?`\[CITE\?\]`( \(record.*?\))?','',rest)
    ax=re.search(r'arXiv:([\w./-]+?)\.?(?:\s|$)',rest); doi=re.search(r'doi:(\S+?)\.?(?:\s|$)',rest)
    rest=re.sub(r' ?(arXiv|doi):\S+','',rest).strip()
    i=rest.find(' *')
    t,v=(rest[:i],rest[i+1:]) if i>=0 else (rest,'')
    t=t.rstrip('.'); names=[a.strip() for a in re.findall(r"([^,&]+, (?:[A-Z]\.[- ]?)+(?:-[A-Z]\.)?)",au.replace(', &',',').replace('&',''))]
    names=[n.strip(' ,') for n in names]
    sur=asc(names[0].split(',')[0]); k=sur.lower().replace('-','').replace(' ','')+yr; assert k not in keys.values(); keys[(names[0].split(',')[0],yr)]=k
    f=dict(author=' and '.join(names),title='{'+t+'}',year=yr)
    j=re.match(r'\*(.*?)\*(.*)',v); typ='misc'
    if j:
        ven,tail=j.group(1),j.group(2).strip(' ,.')
        a=re.match(r'(\d+)(?:\(([\d]+)\))?(?:, ([\w–]+))?$',tail)
        conf=re.search('Proceedings|Conference|Advances|Digest',ven)
        if conf:
            typ='inproceedings'; f['booktitle']=ven
            p=re.search(r'(\d+–\d+)$',tail); tail2=tail[:p.start()].strip(' ,') if p else tail
            if p: f['pages']=p.group(1)
            if tail2.startswith('PMLR'): f['series']='PMLR'; f['volume']=tail2.split()[1]
            elif tail2: f['volume']=tail2
        else:
            typ='article'; f['journal']=ven; assert a,(e,tail); f['volume']=a.group(1)
            if a.group(2): f['number']=a.group(2)
            if a.group(3): f['pages']=a.group(3)
    if doi: f['doi']=doi.group(1)
    if ax and not j: f['howpublished']='arXiv:'+ax.group(1)
    elif ax: f['eprint']=ax.group(1); f['archivePrefix']='arXiv'
    if note: f['annote']=note
    f={a:b.replace('–','--').replace('ü','{\\"u}').replace('&','\\&') for a,b in f.items()}
    bib.append('@%s{%s,\n%s\n}\n'%(typ,k,',\n'.join('  %-13s = {%s}'%x for x in f.items())))
open('docs/paper/references.bib','w',encoding='utf-8',newline='\n').write('% Entries checked December 2026. "annote" marks sources whose full text was not opened.\n\n'+'\n'.join(bib))
used=set()
def key(n,y):
    n=n.split(' et al')[0].split(' and ')[0].strip(); k=keys[(n,y)]; used.add(k); return k
NAME=r"[A-Z][\w-]+(?:-[A-Z]\w+)?(?:\s+et\s+al\.|\s+and\s+[A-Z][\w-]+)?"
# ---------- inline
TAB={'1':'tab:labels','2':'tab:main','3':'tab:routing','4':'tab:energy','5':'tab:latency','A1':'tab:old40','A2':'tab:old144','A3':'tab:oldacc','A4':'tab:oldrouting','A5':'tab:oldrouting40'}
FIG={'1':'fig:curves','2':'fig:hybrid','A1':'fig:oldcurves','A2':'fig:oldhybrid'}
def inline(t):
    st=[]
    def keep(x): st.append(x); return '\x01%d\x02'%(len(st)-1)
    t=re.sub(r'\$([^$]+)\$',lambda m:keep('$'+m.group(1)+'$'),t)
    t=re.sub(r'`\[PENDING: ([^\]]*)\]`',lambda m:keep('\\pending{'+m.group(1).replace('_','\\_')+'}'),t)
    t=t.replace('[PENDING]',keep('\\pendingcell{}')).replace('`[CITE?]`',keep('\\citecheck{}'))
    t=re.sub(r'`([^`]+)`',lambda m:keep('\\texttt{'+m.group(1).replace('_','\\_')+'}'),t)
    def par(m):
        parts=re.split(r';\s*',m.group(1)); ks=[]
        for p in parts:
            q=re.fullmatch(r'('+NAME+r'),\s+(\d{4})',p,re.S)
            if not q: return m.group(0)
            ks.append(key(' '.join(q.group(1).split()),q.group(2)))
        return keep('\\citep{'+','.join(ks)+'}')
    t=re.sub(r'\(([^()]*?\d{4})\)',par,t)
    t=re.sub(r'('+NAME+r')\s+\((\d{4})\)',lambda m:keep('\\citet{'+key(' '.join(m.group(1).split()),m.group(2))+'}'),t)
    t=re.sub(r'Section\s+(\d(?:\.\d)?)',lambda m:keep('Section~\\ref{sec:'+m.group(1)+'}'),t)
    t=re.sub(r'(?<!\*)Table\s+(A\d|\d)',lambda m:keep('Table~\\ref{'+TAB[m.group(1)]+'}'),t)
    t=re.sub(r'(?<!\*)Figure\s+(A\d|\d)',lambda m:keep('Figure~\\ref{'+FIG[m.group(1)]+'}'),t)
    t=re.sub(r'\bk = (\d+)',lambda m:keep('$k = '+m.group(1)+'$'),t)
    t=re.sub(r'\bk(?= records)',lambda m:keep('$k$'),t)
    t=re.sub(r'([&%#_])',r'\\\1',t)
    t=re.sub(r'\*\*(.+?)\*\*',r'\\textbf{\1}',t,flags=re.S); t=re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)',r'\\emph{\1}',t)
    t=re.sub(r'"([^"]+)"',r"``\1''",t)
    t=re.sub(r'([−+])(?=\d)',lambda m:'$'+m.group(1).replace('−','-')+'$',t).replace('−','$-$').replace('÷','$\\div$')
    t=t.replace('–','--').replace('µ','\\textmu{}').replace('×','$\\times$')
    while '\x01' in t: t=re.sub('\x01(\\d+)\x02',lambda m:st[int(m.group(1))],t)
    return t
# ---------- blocks
out=[];L=main.split('\n');i=0;cap=None;n=len(L)
def para(i):
    j=i
    while j<n and L[j].strip(): j+=1
    return '\n'.join(L[i:j]),j
appendixfix=lambda t:t.replace('The full audit is in `results_fi2010_draft.md`, Section 5.2.','% TODO: full audit is in results_fi2010_draft.md, Sec. 5.2; move to an appendix\n')
while i<n:
    l=L[i]
    if not l.strip() or l.strip()=='---': i+=1; continue
    m=re.match(r'(#{2,3}) (?:(\d(?:\.\d)?)\.? )?(.*)',l)
    if m:
        c='section' if m.group(1)=='##' else 'subsection'
        out.append('\\%s%s{%s}'%(c,'' if m.group(2) else '*',inline(m.group(3)))+('\n\\label{sec:%s}'%m.group(2) if m.group(2) else '')); i+=1; continue
    if l.startswith('$$'):
        j=i+1
        while not L[j].startswith('$$'): j+=1
        out.append('\\begin{equation}\n'+'\n'.join(L[i+1:j])+'\n\\end{equation}'); i=j+1; continue
    if l.startswith('|'):
        j=i
        while j<n and L[j].startswith('|'): j+=1
        rows=[[inline(c.strip()) for c in r.strip().strip('|').split('|')] for r in L[i:j] if not re.match(r'^\|[-| ]+\|$',r)]
        if rows[0][0]=='' : pass
        num,c=cap; w=len(rows[0])
        out.append('\\begin{table}[tbp]\n\\centering\n\\caption{%s}\n\\label{%s}\n\\small\n\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}{l%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}'%(c,TAB[num],'c'*(w-1),' & '.join(rows[0]),' \\\\\n'.join(' & '.join(r) for r in rows[1:])))
        cap=None; i=j; continue
    if l.startswith('!['):
        img=re.search(r'\((.*?)\.png\)',l).group(1); i+=1
        while not L[i].strip(): i+=1
        t,i=para(i); q=re.match(r'\*\*Figure (A\d|\d)\.\*\* (.*)',t,re.S)
        out.append('\\begin{figure}[tbp]\n\\centering\n\\includegraphics[width=\\textwidth]{%s.pdf}\n\\caption{%s}\n\\label{%s}\n\\end{figure}'%(img,inline(q.group(2)),FIG[q.group(1)])); continue
    if re.match(r'(- |\d\. )',l):
        env='itemize' if l.startswith('- ') else 'enumerate'; items=[];
        while i<n and L[i].strip():
            if re.match(r'(- |\d\. )',L[i]): items.append(re.sub(r'^(- |\d\. )','',L[i]))
            else: items[-1]+='\n'+L[i].strip()
            i+=1
        out.append('\\begin{%s}\n'%env+'\n'.join('  \\item '+inline(x) for x in items)+'\n\\end{%s}'%env); continue
    t,i=para(i)
    q=re.match(r'\*\*Table (A\d|\d)\.\*\* (.*)',t,re.S)
    if q: cap=(q.group(1),inline(q.group(2))); continue
    if t.startswith('>'): out.append('\\begin{quote}\n'+inline(re.sub(r'(?m)^> ?','',t))+'\n\\end{quote}'); continue
    t=inline(appendixfix(t)).replace('\\% TODO','% TODO').replace('results\\_fi2010\\_draft','results_fi2010_draft')
    t=re.sub(r'^\\textbf\{([^{}]*[.?])\}\s',r'\\paragraph{\1} ',t)
    out.append(t)
assert cap is None
bodytex='\n\n'.join(out)
bodytex=bodytex.replace('\n\n\\begin{equation}','\n\\begin{equation}').replace('\\end{equation}\n\n','\\end{equation}\n')
bodytex=bodytex.replace('\\textbf{Contributions.}','\\medskip\\noindent\\textbf{Contributions.}').replace('\\includegraphics[width=\\textwidth]{figures/fig_hybrid','\\includegraphics[width=0.65\\textwidth]{figures/fig_hybrid')
pre=r'''% Q-SPINN paper, LaTeX version of paper_draft.md (generated from it; keep the two in step).
% Build: pdflatex paper_draft; bibtex paper_draft; pdflatex paper_draft (twice)
% 144-feature results are final. Still open at k = 20 and 50: the 40-feature test and DeepLOB with its authors' recipe.
\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,microtype,textcomp}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb,bbm}
\usepackage{graphicx,booktabs,adjustbox,xcolor}
\usepackage[skip=6pt]{caption}
\usepackage[round,authoryear]{natbib}
\usepackage[hidelinks]{hyperref}
\emergencystretch=2em

% Draft markers. They print in colour; search for \pending and \citecheck before submission.
\newcommand{\pending}[1]{\textcolor{red}{[PENDING: #1]}}
\newcommand{\pendingcell}{\textcolor{red}{[pending]}}
\newcommand{\citecheck}{\textcolor{blue}{[CITE?]}}

% Other title options:
%   When Should the Expensive Model Run? Spiking-Network Confidence as a Routing Signal for Limit Order Books
%   Routing Between a Spiking Network and a Physics-Informed Model on FI-2010 After Correcting Its Label Timing
\title{Confidence Routing Between a Spiking Network and a Heavier Model for Limit-Order-Book Prediction, with Future-Only Labels for FI-2010}
\author{[Authors to be completed]}
\date{Draft, December 2026}

\begin{document}
\maketitle

\begin{abstract}
'''
tex=pre+inline(abstract)+'\n\\end{abstract}\n\n\\noindent\\textbf{Keywords:} '+inline(kw)+'\n\n'+bodytex+'\n\n\\bibliographystyle{plainnat}\n\\bibliography{references}\n\n\\end{document}\n'
tex=tex.replace('\\mathbb{1}','\\mathbbm{1}')
open('docs/paper/paper_draft.tex','w',encoding='utf-8',newline='\n').write(tex)
print('uncited keys',set(keys.values())-used); print('leftover',re.findall(r'.*(?:\(\d{4}\)|\*\*|`\[).*',tex))
print('nonascii',set(re.findall(r'[^\x00-\x7f]',tex)))
norm=lambda x:re.findall(r'\d+\.\d+',x)
print('decimals md/tex',len(norm(abstract+main)),len(norm(tex)))
