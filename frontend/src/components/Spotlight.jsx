import { useEffect } from 'react';

export default function Spotlight() {
  useEffect(()=>{
    const media = matchMedia('(hover:hover) and (pointer:fine) and (prefers-reduced-motion:no-preference)');
    let frame, active = [];
    function reset() {
      cancelAnimationFrame(frame);
      active.forEach(el=>el.removeAttribute('data-lit'));
      active=[];
    }
    function move(e) {
      if (!media.matches || e.pointerType !== 'mouse') return reset();
      const {target,clientX,clientY}=e;
      cancelAnimationFrame(frame);
      frame=requestAnimationFrame(()=>{
        const next=[target.closest('.card,.hero-card'),target.closest('.nav-link,.btn,.quick-link')]
          .filter(el=>el && !el.querySelector('video') && !el.matches(':disabled'));
        active.filter(el=>!next.includes(el)).forEach(el=>el.removeAttribute('data-lit'));
        next.forEach(el=>{
          const rect=el.getBoundingClientRect();
          el.style.setProperty('--mouse-x', (clientX-rect.left)+'px');
          el.style.setProperty('--mouse-y', (clientY-rect.top)+'px');
          el.setAttribute('data-lit','');
        });
        active=next;
      });
    }
    document.addEventListener('pointermove',move,{passive:true});
    document.addEventListener('pointerleave',reset);
    window.addEventListener('blur',reset);
    window.addEventListener('scroll',reset,true);
    media.addEventListener('change',reset);
    return ()=>{
      reset();
      document.removeEventListener('pointermove',move);
      document.removeEventListener('pointerleave',reset);
      window.removeEventListener('blur',reset);
      window.removeEventListener('scroll',reset,true);
      media.removeEventListener('change',reset);
    };
  },[]);
  return null;
}
