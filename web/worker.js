// The online recording page's server. The page and tunes are static files; this only handles
// invites and takes. Nothing here can read a recording back: web.py does that from the Mac.
const MAX_BYTES = 12_000_000; // a minute, even from a phone that records at 96 kHz
const STYLES = ['hum', 'da', 'words', 'piano'];

const reply = (body, status = 200) => Response.json(body, {status, headers: {'Cache-Control': 'no-store'}});

async function send(request, env, invite, query) {
  const [tune, style] = ['tune', 'style'].map(k => query.get(k) ?? '');
  const singer = (query.get('singer') ?? '').trim().replace(/\s+/g, ' ').slice(0, 40);
  if (!singer || !/^\w{1,40}$/.test(tune) || !STYLES.includes(style))
    return reply({error: 'Pick a tune and enter a name.'}, 400);
  const size = Number(request.headers.get('Content-Length'));
  if (!(size > 0 && size <= MAX_BYTES)) return reply({error: 'That recording is too long.'}, 413);
  const wav = await request.arrayBuffer();
  const start = new TextDecoder('latin1').decode(wav.slice(0, 12));
  if (!/^RIFF[^]{4}WAVE$/.test(start)) return reply({error: "That isn't a WAV recording."}, 400);

  const sent = new Date().toISOString();
  const random = [...crypto.getRandomValues(new Uint8Array(4))].map(b => b.toString(16).padStart(2, '0'));
  const id = `web-${sent.slice(0, 19).replace(/[-:]/g, '').replace('T', '-')}-${random.join('')}`;
  // One statement, so sending many at once can't slip past the limit.
  const {meta} = await env.DB.prepare(
    `INSERT INTO takes (id, invite, singer, tune, style, sent) SELECT ?1, ?2, ?3, ?4, ?5, ?6
     WHERE (SELECT count(*) FROM takes WHERE invite = ?2) < (SELECT max FROM invites WHERE code = ?2)`)
    .bind(id, invite, singer, tune, style, sent).run();
  if (!meta.changes) return reply({error: 'This invite has sent all its recordings. Thank you!'}, 403);
  try {
    await env.HUMS.put(id, wav);
  } catch (e) {
    await env.DB.prepare('DELETE FROM takes WHERE id = ?').bind(id).run();
    throw e;
  }
  return reply({take: id});
}

async function remove(env, invite, id) {
  const {meta} = await env.DB.prepare(`UPDATE takes SET deleted = 1, singer = '' WHERE id = ? AND invite = ?`)
    .bind(id, invite).run();
  if (!meta.changes) return reply({error: 'Not found'}, 404);
  await env.HUMS.delete(id);
  return reply({});
}

export default {
  async fetch(request, env) {
    const {pathname, searchParams} = new URL(request.url);
    const route = `${request.method} ${pathname}`;
    const take = pathname.match(/^\/take\/([\w-]{1,60})$/)?.[1];
    if (route !== 'GET /invite' && route !== 'POST /take' && !(request.method === 'DELETE' && take))
      return reply({error: 'Not found'}, 404);
    try {
      const invite = request.headers.get('X-Invite') ?? '';
      if (!await env.DB.prepare('SELECT 1 FROM invites WHERE code = ?').bind(invite).first())
        return reply({error: 'This page is invite-only. Open it with the link you were sent.'}, 403);
      if (route === 'GET /invite') return reply({});
      return take ? await remove(env, invite, take) : await send(request, env, invite, searchParams);
    } catch (e) {
      console.error(e); // most likely a free limit, which resets at midnight UTC
      return reply({error: 'The site is full for today. Please try again tomorrow.'}, 503);
    }
  },
};
