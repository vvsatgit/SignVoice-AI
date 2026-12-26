import assert from 'node:assert/strict';
import { once } from 'node:events';

const base = process.argv[2] || 'http://127.0.0.1:5173';
const deadline = setTimeout(() => { throw Error('SignVoice smoke test timed out'); }, 15000);
for (const path of ['/api/health', '/api/model/status', '/api/dataset/stats']) {
  const response = await fetch(base + path);
  assert.equal(response.status, 200);
  const data = await response.json();
  if (path === '/api/health') assert.equal(data.database_ok, true);
  console.log(path, data.trained ?? data.total_samples ?? response.status);
}
for (const channel of ['recognition', 'training']) {
  const ws = new WebSocket(base.replace(/^http/, 'ws') + '/ws/' + channel);
  const receive = async () => JSON.parse((await once(ws, 'message'))[0].data);
  const recognition = channel === 'recognition';
  assert.equal((await receive()).type, recognition ? 'status' : 'training_update');
  ws.send(recognition ? JSON.stringify({ type: 'ping' }) : 'ping');
  let reply = await receive();
  while (reply.type === 'training_update') reply = await receive();
  assert.equal(reply.type, 'pong');
  if (recognition) {
    ws.send(JSON.stringify({type: 'frame', frame: { hands: [], pose: [], face: [] }}));
    const result = await receive();
    assert.equal(result.type, 'prediction');
    assert.equal(result.committed_token, null);
  }
  ws.close();
  console.log(channel, 'OK');
}
clearTimeout(deadline);
