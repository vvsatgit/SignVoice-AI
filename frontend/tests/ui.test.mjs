import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';
const read=name=>readFileSync(new URL('../src/'+name,import.meta.url),'utf8');

test('obsidian tokens, focus and motion safeguards',()=>{
 const css=read('styles/obsidian.css');
 for(const fragment of ['#0D0B12','#743BC4','mask-composite:exclude','prefers-reduced-motion','focus-visible','var(--mouse-x)','var(--mouse-y)']) assert.ok(css.includes(fragment));
});
test('pointer tracking is local to cards and excludes video',()=>{
 const js=read('components/Spotlight.jsx');
 for(const fragment of ['requestAnimationFrame','clientX-rect.left','clientY-rect.top',"querySelector('video')",'pointerleave']) assert.ok(js.includes(fragment));
});
test('saved hand preview renders both recorded hands without a camera',async()=>{
 const server=await createServer({cacheDir:'node_modules/.vite-tests',server:{middlewareMode:true,hmr:false},appType:'custom',optimizeDeps:{noDiscovery:true}});
 try{
   const {default:Preview}=await server.ssrLoadModule('/src/components/Preview.jsx');
   const html=renderToStaticMarkup(React.createElement(Preview,{data:{label:'TEST',frames:[Array(128).fill(1)]}}));
   assert.match(html,/Normalized hand shapes/);
   assert.equal(html.match(/<line /g).length,42);
 }finally{await server.close()}
});
