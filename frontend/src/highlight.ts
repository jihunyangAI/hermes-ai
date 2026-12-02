// 가벼운 Python / R 문법 강조 (주석·문자열·키워드·숫자). Monaco 에디터는 코드 편집 기능과 함께 Phase 3에서 도입.

const PY_KW = new Set('import from as def return if elif else for in while with not and or is None True False lambda class try except raise pass break continue yield global'.split(' '))
const R_KW = new Set('function if else for in while repeat return next break TRUE FALSE NULL NA Inf NaN library suppressPackageStartupMessages'.split(' '))

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

export function highlight(code: string, lang: 'python' | 'r'): string {
  const kw = lang === 'python' ? PY_KW : R_KW
  const re = /(#[^\n]*)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)|([A-Za-z_][\w.]*)/g
  let out = ''
  let last = 0
  for (let m = re.exec(code); m; m = re.exec(code)) {
    out += esc(code.slice(last, m.index))
    const [tok, comment, str, num, word] = m
    if (comment) out += `<span class="tk-c">${esc(tok)}</span>`
    else if (str) out += `<span class="tk-s">${esc(tok)}</span>`
    else if (num) out += `<span class="tk-n">${tok}</span>`
    else if (word && kw.has(word)) out += `<span class="tk-k">${tok}</span>`
    else if (word && code[re.lastIndex] === '(') out += `<span class="tk-f">${tok}</span>`
    else out += esc(tok)
    last = re.lastIndex
  }
  return out + esc(code.slice(last))
}
