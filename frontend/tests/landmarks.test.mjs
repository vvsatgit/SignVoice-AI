import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildRawFrame, describeCameraError, FACE_INDICES } from '../src/services/mediapipe.js';

const points = n => Array.from({ length: n }, (_, i) => ({ x: i / n, y: 0.4, z: -0.1 }));

test('two hands retain all fingers even with duplicate handedness', () => {
  const frame = buildRawFrame({
    landmarks: [points(21), points(21)],
    handedness: [[{categoryName: 'Right'}], [{categoryName: 'Right'}]],
  }, { landmarks: [points(33)] }, { faceLandmarks: [points(478)] });
  assert.deepEqual(frame.hands.map(h => h.label), ['Left', 'Right']);
  assert.deepEqual(frame.hands.map(h => h.landmarks.length), [21, 21]);
  assert.equal(frame.pose.length, 33);
  assert.deepEqual(frame.face, FACE_INDICES.map(i => [i / 478, 0.4, -0.1]));
});

test('missing detections leave all channels empty', () => {
  assert.deepEqual(buildRawFrame(), { hands: [], face: [], pose: [] });
});

test('permission, missing device and busy camera have distinct remedies', () => {
  assert.match(describeCameraError({name: 'NotAllowedError'}), /permission/i);
  assert.match(describeCameraError({name: 'NotFoundError'}), /connect/i);
  assert.match(describeCameraError({name: 'NotReadableError'}), /busy/i);
});
