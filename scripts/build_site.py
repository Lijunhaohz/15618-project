"""Build the project website from its report documents."""
import argparse
import html
import os
import re
import posixpath
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inline(text):
    text = html.escape(text)
    def link(match):
        url = match[2]
        if not url.startswith(('https://', 'http://', '#')):
            if ':' in url:
                return match[1]
            url = posixpath.normpath('docs/' + url)
        return '<a href="' + url + '">' + match[1] + '</a>'
    text = re.sub(r'\[([^\]]+)\]\(([^\s)]+)\)', link, text)
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    return re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)


def render(text):
    output = []
    paragraph = []
    current_list = None
    table = False

    def flush():
        if paragraph:
            output.append('<p>' + inline(' '.join(paragraph)) + '</p>')
            paragraph.clear()

    lines = text.splitlines() + ['']
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if line.startswith('```'):
            flush()
            if current_list:
                output.append(f'</{current_list}>')
                current_list = None
            code = []
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code.append(lines[i])
                i += 1
            if i == len(lines):
                raise ValueError('Unclosed code fence')
            i += 1
            output.append('<pre><code>' + html.escape('\n'.join(code)) + '</code></pre>')
            continue
        if line == '$$':
            flush()
            if current_list:
                output.append(f'</{current_list}>')
                current_list = None
            math = []
            while i < len(lines) and lines[i].strip() != '$$':
                math.append(lines[i].strip())
                i += 1
            if i == len(lines):
                raise ValueError('Unclosed display equation')
            i += 1
            output.append('<div class="math-display">$$\n' + html.escape('\n'.join(math)) + '\n$$</div>')
            continue
        quote = re.match(r'^>\s?(.*)$', line)
        if quote:
            flush()
            if current_list:
                output.append(f'</{current_list}>')
                current_list = None
            if table:
                output.append('</tbody></table></div>')
                table = False
            quoted_lines = [quote[1]]
            while i < len(lines):
                quote = re.match(r'^>\s?(.*)$', lines[i].strip())
                if not quote:
                    break
                quoted_lines.append(quote[1])
                i += 1
            output.append('<blockquote>' + render('\n'.join(quoted_lines)) + '</blockquote>')
            continue

        heading = re.match(r'^(#{3,6})\s+(.+?)\s*#*\s*$', line)
        rule = re.fullmatch(r'(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,}', line)
        item = re.match(r'^(?:(\d+)\.|(-))\s+(.+)', line)
        kind = ('ol' if item[1] else 'ul') if item and not rule else None
        if not line and current_list and i < len(lines):
            next_item = re.match(r'^(?:(\d+)\.|(-))\s+(.+)', lines[i].strip())
            if next_item and ('ol' if next_item[1] else 'ul') == current_list:
                continue
        if current_list and kind != current_list:
            output.append(f'</{current_list}>')
            current_list = None
        if table and not line.startswith('|'):
            output.append('</tbody></table></div>')
            table = False
        figure = re.fullmatch(r'!\[(.*?)\]\((.*?)\)', line)
        if figure:
            flush()
            path = posixpath.normpath('docs/' + figure[2])
            output.append('<figure><img style="width:100%;height:auto" src="' + html.escape(path, quote=True) + '" alt="' + html.escape(figure[1], quote=True) + '"><figcaption>' + inline(figure[1]) + '</figcaption></figure>')
        elif heading:
            flush()
            level = len(heading[1])
            output.append(f'<h{level}>' + inline(heading[2]) + f'</h{level}>')
        elif rule:
            flush()
            output.append('<hr>')
        elif line.startswith('|'):
            flush()
            cells = [c.strip() for c in line.strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?', c) for c in cells):
                continue
            tag = 'td' if table else 'th'
            if not table:
                output.append('<div class="table-wrap"><table><thead>')
            output.append('<tr>' + ''.join(f'<{tag}>' + inline(c) + f'</{tag}>' for c in cells) + '</tr>')
            if not table:
                output.append('</thead><tbody>')
                table = True
        elif kind:
            flush()
            if not current_list:
                output.append(f'<{kind}>')
                current_list = kind
            content = [item[3]]
            while i < len(lines):
                if lines[i].startswith(('  ', '\t')):
                    content.append(re.sub(r'^(?: {1,3}|\t)', '', lines[i]))
                    i += 1
                elif not lines[i].strip() and i + 1 < len(lines) and lines[i + 1].startswith(('  ', '\t')):
                    content.append('')
                    i += 1
                else:
                    break
            body = render('\n'.join(content)) if len(content) > 1 else inline(content[0])
            output.append('<li>' + body + '</li>')
        elif line:
            paragraph.append(line)
        else:
            flush()
    return '\n'.join(output)


def build(source_path, output_path, label):
    source = (ROOT / source_path).read_text()
    title = source.splitlines()[0].removeprefix('# ')
    parts = re.split(r'^## (.+)\s*$', source, flags=re.MULTILINE)
    intro = '\n'.join(parts[0].splitlines()[1:])
    navigation, sections = [], []
    for i in range(1, len(parts), 2):
        heading = parts[i].strip().rstrip(':').strip()
        anchor = re.sub(r'[^a-z0-9]+', '-', heading.lower()).strip('-')
        navigation.append(f'<a href="#{anchor}">{html.escape(heading)}</a>')
        sections.append(f'<section id="{anchor}"><span class="number">{(i+1)//2:02}</span><div><h2>{html.escape(heading)}</h2>{render(parts[i+1])}</div></section>')
    is_proposal = source_path == 'docs/proposal.md'
    is_milestone = source_path == 'docs/milestone.md'
    is_algorithm = source_path == 'docs/algorithm.md'
    document_id = 'proposal' if is_proposal else 'milestone' if is_milestone else 'algorithm'
    tabs = []
    for href, name, active in [('index.html', 'Proposal', is_proposal),
                               ('milestone.html', 'Milestone Report', is_milestone),
                               ('algorithm.html', 'Algorithm Specification', is_algorithm),
                               ('final.html', 'Final Report', False)]:
        text = '<strong>' + name + '</strong>' if active else name
        current = ' aria-current="page"' if active else ''
        tabs.append('<a href="' + href + '"' + current + '>' + text + '</a>')
    tabs_html = '<header aria-label="Project documents"><div>' + ' &nbsp; / &nbsp; '.join(tabs) + '</div></header>'
    project_url = re.search(r'(?m)^\*\*Project URL\*\*[ \t]*\n(?:[ \t]*\n)*[^\n]+', intro)
    url_html = render(project_url[0]) if project_url else '<p><strong>Project URL</strong></p><p><a href="https://Lijunhaohz.github.io/15618-project/">https://Lijunhaohz.github.io/15618-project/</a></p>'
    team_html = '<div class="team"><div><span>TEAM</span>Estella Xie <small>ziyoux</small><br>Junhao Li <small>junhaoli</small></div><div class="project-url">' + url_html + '</div></div>'
    report_intro = render('\n'.join(line for line in intro.splitlines() if not line.startswith('**Estella Xie'))) if is_milestone else ''
    pdf_path = 'docs/proposal.pdf' if is_proposal else 'docs/milestone.pdf' if is_milestone else None
    page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    page += '<meta name="description" content="15-618 exposure fusion project: implementation progress, measured results, and revised schedule.">'
    if is_algorithm:
        page += '<script>window.MathJax = {tex: {inlineMath: [["$", "$"], ["\\\\(", "\\\\)"]]}};</script>'
        page += '<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"></script>'
    page += '<title>' + html.escape(title + ' — ' + label) + '</title><link rel="stylesheet" href="assets/style.css"></head>'
    page += '<body><a class="skip" href="#' + document_id + '">Skip to ' + label.lower() + '</a>' + tabs_html
    page += '<main><div class="hero"><h1>' + html.escape(title) + '</h1>' + team_html + report_intro
    page += '</div><div class="document" id="' + document_id + '"><aside><div class="eyebrow">' + html.escape('IN THIS ' + label.upper()) + '</div><nav aria-label="' + html.escape(label, quote=True) + ' sections">'
    page += ''.join(navigation) + '</nav>'
    if pdf_path:
        page += '<a href="' + pdf_path + '">Download PDF ↗</a><br>'
    page += '<a href="' + source_path + '">Markdown source ↗</a></aside><article>'
    page += '\n'.join(sections) + '</article></div></main><footer>Estella Xie &amp; Junhao Li · 15-618 · CUDA-Accelerated Multi-Exposure Image Fusion</footer></body></html>'
    (ROOT / output_path).write_text(page)
    print('Built ' + output_path + ' from ' + source_path)


def build_final_report():
    source_path = ROOT / 'docs/final_report.tex'
    source = source_path.read_text()
    bibliography = re.search(r'\\begin\{thebibliography\}\{[^}]+\}(.*?)\\end\{thebibliography\}', source, re.S)
    if not bibliography:
        raise ValueError('Final report bibliography not found')
    keys = re.findall(r'\\bibitem\{([^}]+)\}', bibliography[1])
    citations = {key: index for index, key in enumerate(keys, 1)}

    def citation(match):
        return ', '.join(r'\hyperlink{ref-' + key + '}{[' + str(citations[key]) + ']}'
                         for key in match[1].split(','))

    source = re.sub(r'\\cite\{([^}]+)\}', citation, source)
    bibliography = re.sub(r'\\bibitem\{([^}]+)\}',
                          lambda match: r'\item \hypertarget{ref-' + match[1] + '}{}',
                          bibliography[1])
    source = re.sub(r'\\begin\{thebibliography\}\{[^}]+\}.*?\\end\{thebibliography\}',
                    lambda match: r'\section*{References}' + '\n' + r'\begin{enumerate}'
                    + bibliography + r'\end{enumerate}', source, flags=re.S)

    table_break = r'\vspace{0.75em}'
    if source.count(table_break) != 1:
        raise ValueError('Expected the two performance tables in one LaTeX table')
    source = source.replace(table_break, r'\end{singlespace}\end{table}' + '\n'
                            + r'\begin{table}[h]\centering\begin{singlespace}\small')
    source = re.sub(r'\\shortstack\{\\scriptsize\s+([^{}]*?)\\\\\\scriptsize\s+([^{}]*?)\}',
                    lambda match: match[1].strip() + ' (' + match[2].strip() + ')', source)

    for image in ('gpu-buffer-mapping', 'comprehensive-speedup'):
        pdf = ROOT / 'docs/imgs' / (image + '.pdf')
        png = ROOT / 'docs/imgs' / ('web-' + image + '.png')
        if shutil.which('pdftoppm'):
            subprocess.run(['pdftoppm', '-png', '-singlefile', '-r', '144', str(pdf),
                            str(png.with_suffix(''))], check=True)
        elif shutil.which('sips'):
            subprocess.run(['sips', '-s', 'format', 'png', str(pdf), '--out', str(png)],
                           check=True, stdout=subprocess.DEVNULL)
        else:
            raise RuntimeError('Building the final report requires pdftoppm or sips')
        source = source.replace('imgs/' + image + '.pdf', 'imgs/web-' + image + '.png')

    pandoc = os.environ.get('PANDOC', 'pandoc')
    body = subprocess.run([pandoc, '-f', 'latex', '-t', 'html', '--mathjax',
                           '--shift-heading-level-by=1', '--number-sections', '--wrap=none'],
                          input=source, text=True, capture_output=True, check=True).stdout
    body = body.replace('src="imgs/', 'src="docs/imgs/')
    equations = re.findall(r'\\begin\{equation\}(.*?)\\end\{equation\}', source, re.S)
    for index, equation in enumerate(equations, 1):
        label = re.search(r'\\label\{([^}]+)\}', equation)
        if label:
            body = re.sub(r'<span class="math display">(?=\\\[\\begin\{equation\}[^<]*?\\label\{'
                          + re.escape(label[1]) + r'\})',
                          '<span class="math display" id="' + html.escape(label[1], quote=True) + '">',
                          body, count=1)
            body = body.replace('[' + label[1] + ']</a>', str(index) + '</a>')
    for tag, name in (('figcaption', 'Figure'), ('caption', 'Table')):
        counter = iter(range(1, 1000))
        body = re.sub('<' + tag + '>', lambda match: match[0] + name + ' '
                      + str(next(counter)) + ': ', body)
    parts = re.split(r'(?=<h2\b)', body)
    intro = parts.pop(0)
    navigation, sections = [], []
    for part in parts:
        heading = re.match(r'<h2[^>]*\bid="([^"]+)"[^>]*>(.*?)</h2>', part, re.S)
        if not heading:
            if part.strip():
                raise ValueError('Unexpected content before final report heading')
            continue
        navigation.append('<a href="#' + heading[1] + '">' + heading[2] + '</a>')
        sections.append('<section><span class="number">' + str(len(sections) + 1).zfill(2)
                        + '</span><div>' + part + '</div></section>')

    tabs = [('index.html', 'Proposal'), ('milestone.html', 'Milestone Report'),
            ('algorithm.html', 'Algorithm Specification'), ('final.html', 'Final Report')]
    links = ['<a href="' + href + '"' + (' aria-current="page"' if href == 'final.html' else '')
             + '>' + ('<strong>' + name + '</strong>' if href == 'final.html' else name) + '</a>'
             for href, name in tabs]
    page = '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    page += '<meta name="viewport" content="width=device-width, initial-scale=1">'
    page += '<title>CUDA-Accelerated Multi-Exposure Image Fusion — Final Report</title>'
    page += '<link rel="stylesheet" href="assets/style.css">'
    page += '<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"></script>'
    page += '</head><body><a class="skip" href="#final-report">Skip to final report</a>'
    page += '<header aria-label="Project documents"><div>' + ' &nbsp; / &nbsp; '.join(links) + '</div></header>'
    page += '<main><div class="hero"><h1>CUDA-Accelerated Multi-Exposure Image Fusion</h1>'
    page += '<div class="team"><div><span>TEAM</span>Estella Xie<br>Junhao Li</div></div>'
    page += '<div class="project-url">' + intro + '</div></div>'
    page += '<div class="document final-report" id="final-report"><aside><div class="eyebrow">IN THIS REPORT</div>'
    page += '<nav aria-label="Final report sections">' + ''.join(navigation) + '</nav>'
    page += '<a href="docs/final_report.pdf" download>Download PDF</a><br>'
    page += '<a href="docs/final_report.tex" download>Download LaTeX source</a></aside><article>'
    page += '\n'.join(sections) + '</article></div></main>'
    page += '<footer>Estella Xie &amp; Junhao Li · 15-618 · CUDA-Accelerated Multi-Exposure Image Fusion</footer></body></html>'
    (ROOT / 'final.html').write_text(page)
    print('Built final.html from docs/final_report.tex')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-only', action='store_true', help='rebuild only the final report')
    args = parser.parse_args()
    if not args.final_only:
        build('docs/proposal.md', 'index.html', 'Proposal')
        build('docs/proposal.md', 'proposal.html', 'Proposal')
        build('docs/milestone.md', 'milestone.html', 'Milestone Report')
        build('docs/algorithm.md', 'algorithm.html', 'Algorithm Specification')
    build_final_report()
