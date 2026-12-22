// Two families of curves share a clock with the voice emblem.
const canvas = document.getElementById('tide');
const ctx = canvas.getContext('2d');
const emblem = document.querySelector('.emblem');
const button = document.getElementById('animate-sky');
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const gsap = window.gsap;
let width, height, center, radius, frame, previous = 0, time = 0;
let active = false, paused = reduce.matches, motion, reveal;
let pointer = 0, drift = 0;

function size() {
  if (!active || !ctx) return;
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  const ratio = Math.min(devicePixelRatio, 2);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  center = emblem.offsetTop + emblem.offsetHeight / 2;
  radius = emblem.offsetWidth / 2;
  paint();
}

function paint() {
  ctx.clearRect(0, 0, width, height);
  const t = time * .55;
  // A pair of folded filaments converges on the central voice.
  for (const sign of [-1,1]) {
    ctx.save();
    ctx.translate(width / 2, center);
    ctx.scale(sign, 1);
    const reach = width / 2 - radius * 1.19;
    const amplitude = Math.min(height * .1, width * .098);
    const phase = t + sign * .76 + drift;
    ctx.lineWidth = .85;
    const ink = ctx.createLinearGradient(radius,0,width/2,0);
    ink.addColorStop(0,'#ffffff00');
    ink.addColorStop(.24,'#fff9e5a8');
    ink.addColorStop(1,'#fff8dc80');
    ctx.strokeStyle = ink;
    for (let i=0; i<=26; i++) {
      const f = i / 26;
      ctx.globalAlpha = .38 + .57 * (1-f)**3;
      ctx.beginPath();
      for (let x=0; x<=reach+6; x+=5) {
        const u = x / reach;
        const y = amplitude * Math.pow(u,.8) * (
          Math.sin(7.5*u + 2.6*f + .66*Math.sin(phase)) * .84 +
          Math.sin(13*u + f + phase) * .13 + .36*(f-.5)
        );
        ctx.lineTo(x+radius*1.19, y);
      }
      ctx.stroke();
    }
    ctx.restore();
  }
  // Iridescent contour lines. The center remains open for the language control.
  const depth = Math.min(height*.235,width*.24);
  for (let layer=0; layer<3; layer++) {
    const color = ['#8195f600','#5c74dd00','#465dc600'][layer];
    const fill = ctx.createLinearGradient(0,height-depth,0,height);
    fill.addColorStop(0,color);
    fill.addColorStop(1,['#6e89e98a','#6f75d970','#3957b978'][layer]);
    for (let i=0; i<=24; i++) {
      const f=i/24;
      ctx.beginPath();
      for (let x=0;x<=width+6;x+=6) {
        const u=x/width;
        const edge = Math.pow(Math.abs(2*u-1),1.65);
        const phase = 7.8*u + layer*2.2 + .54*Math.sin(t+layer) + drift;
        const y=height-depth*(.32 + edge*.65 - layer*.18 - f*.39 +
          .28*Math.cos(phase+f*1.4) + .09*Math.sin(15*u+t+layer+f));
        ctx.lineTo(x,y);
      }
      ctx.strokeStyle=i===0?'#ffffffa0':'#fffafd45';
      ctx.lineWidth=i===0?1.2:.7;
      ctx.stroke();
      if(i===0) {
        ctx.lineTo(width,height);ctx.lineTo(0,height);ctx.closePath();
        ctx.fillStyle=fill;ctx.fill();
      }
    }
  }
}

function tick(now) {
  frame = requestAnimationFrame(tick);
  if (now-previous < 40) return;
  time += Math.min(now-previous,80)/1000;
  previous = now;
  drift += (pointer-drift)*.07;
  paint();
}

function sync() {
  cancelAnimationFrame(frame);
  const run = active && !paused && !document.hidden;
  if (run && ctx) frame = requestAnimationFrame(tick);
  motion?.paused(!run);
  if (!run) reveal?.progress(1);
  const label = paused ? 'Play animation' : 'Pause animation';
  button.title = label;
  button.setAttribute('aria-label',label);
  button.querySelector('path').setAttribute('d',paused?'M7 5 18 12 7 19Z':'M8 5v14M16 5v14');
}

button.addEventListener('click',()=>{paused=!paused;sync();});
reduce.addEventListener('change',()=>{paused=reduce.matches;sync();});
document.addEventListener('visibilitychange',sync);
new ResizeObserver(size).observe(canvas);
canvas.parentElement.addEventListener('pointermove',e=>{pointer=(e.clientX/width-.5)*.72;});

export function sky(visible) {
  active=visible;
  if (visible) {
    size();
    if (gsap && !motion) {
      motion=gsap.timeline({paused:true})
        .to('.halo',{rotation:360,duration:74,ease:'none',repeat:-1})
        .to('.sun',{y:-6,duration:2.6,ease:'sine.inOut',repeat:-1,yoyo:true},0)
        .to('.sound i',{scaleY:.48,stagger:{each:.12,repeat:-1,yoyo:true},duration:.72,ease:'sine.inOut'},0);
      for (const el of document.querySelectorAll('.sky-actions button,.sky-dashboard')) {
        el.addEventListener('pointerenter',()=>{if (!paused) gsap.to(el,{y:-3,duration:.32,ease:'power3.out'});});
        el.addEventListener('pointerleave',()=>gsap.to(el,{y:0,duration:.3}));
      }
    }
    if (gsap && !paused) {
      reveal?.progress(1);
      reveal=gsap.timeline({defaults:{ease:'power3.out'}})
        .from('.sky-nav',{opacity:0,y:-12,duration:.65})
        .from('.emblem',{scale:.7,opacity:0,duration:1.1,ease:'back.out(1.35)'},.04)
        .from('.intro h1,.intro p,.sky-actions,.sky-language',{opacity:0,y:24,duration:.82,stagger:.09},.12);
    }
  }
  sync();
}

export function enterView(section) {
  if (!gsap || paused) return;
  gsap.fromTo(section.querySelectorAll('.panel,.tile'),{y:12,opacity:0},{
    y:0,opacity:1,duration:.45,ease:'power3.out',stagger:.038,overwrite:true,clearProps:'opacity,transform',
  });
}
