// 설치 파일 빌드 전에: PC의 uv.exe를 번들용 위치로 복사한다 (설치하는 PC에 uv가 없어도 동작하도록)
import { execSync } from 'node:child_process'
import { copyFileSync, mkdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const uv = execSync('where uv', { encoding: 'utf8' }).split(/\r?\n/).find((l) => l.toLowerCase().endsWith('uv.exe'))
if (!uv) throw new Error('uv.exe를 찾을 수 없습니다. https://docs.astral.sh/uv/ 에서 설치하세요.')
const dest = join(here, '..', 'src-tauri', 'bin', 'uv.exe')
mkdirSync(dirname(dest), { recursive: true })
copyFileSync(uv, dest)
console.log(`uv 복사: ${uv} -> ${dest}`)
