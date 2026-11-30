import { createFrozenMark } from './frozen-mark.js?v=v38';
import { videoFullyBuffered } from './video-warm.js?v=v38';
import { METHOD_PARTS, createMethodDiagram, sampleMethodFlow } from './method-diagram.js?v=v38';
const media='assets/media/inline-v1/';
function video(name){const descriptions={human:'Human first-person demonstrations',robot:'Robot demonstrations from the head camera',execution:'Whole-body clothes collection'};return `<video aria-label="${descriptions[name]}" muted playsinline loop preload="none" data-src="${media}method-${name}.mp4" poster="${media}method-${name}-poster.webp"></video>`}
function expandedStages(){return `<div class="mo-stages mo-stages-expanded">
 <article class="mo-stage mo-human"><h3>Latent-action pretraining</h3><div class="mo-stage-flow" data-training-flow="human"><div class="mo-stage-video">${video('human')}</div><div class="mo-stage-targets"><div class="mo-lam mo-flow-node"><svg class="mo-lam-frost" viewBox="0 0 32 32" aria-hidden="true"></svg>Frozen LAM</div><div class="mo-latent mo-flow-node">Latent action <span>32D</span></div></div><svg class="mo-stage-wires" aria-hidden="true"></svg></div></article>
 <div class="mo-transfer"><span>Pretrained weights</span><i aria-hidden="true">→</i></div>
 <article class="mo-stage mo-robot"><h3>Robot post-training</h3><div class="mo-stage-flow" data-training-flow="robot"><div class="mo-stage-video">${video('robot')}</div><div class="mo-stage-targets"><div class="mo-robot-actions"><div class="mo-target-label">Robot actions</div><div class="mo-action-components"><span>Neck<small>2D</small></span><span>Hands<small>14D</small></span><span>SONIC token<small>64D</small></span></div></div></div><svg class="mo-stage-wires" aria-hidden="true"></svg></div></article>
 </div>`}
export function createMethodVideoController(video, { mayPlay, shouldSuspend, signal } = {}) {
  let saved = null, restoring = false, disposed = false;
  function suspend() {
    if (!video.getAttribute('src') || videoFullyBuffered(video)) return;
    if (!saved) saved = { time: Number.isFinite(video.currentTime) ? video.currentTime : 0, rate: video.playbackRate || 1 };
    restoring = false;
    video.pause(); video.removeAttribute('src'); video.preload = 'none'; video.load();
  }
  function sync() {
    if (disposed) return;
    if (!mayPlay()) {
      video.pause();
      if (shouldSuspend()) suspend();
      return;
    }
    if (!video.getAttribute('src')) {
      video.dataset.sourceAssignedAt = performance.now().toFixed(1);
      video.preload = 'auto'; video.src = video.dataset.src; video.load();
    }
    if (saved) {
      if (video.readyState < 1) return;
      const end = Number.isFinite(video.duration) ? Math.max(0, video.duration - .05) : saved.time;
      const target = Math.min(saved.time, end);
      if (!restoring) {
        restoring = true; video.playbackRate = saved.rate;
        if (Math.abs(video.currentTime - target) > .05) {
          try { video.currentTime = target; } catch { restoring = false; return; }
        }
      }
      if (video.seeking || video.readyState < 2 || Math.abs(video.currentTime - target) > .1) return;
      saved = null; restoring = false;
    }
    if (!video.paused) return;
    video.play().then(() => { if (disposed || !mayPlay()) video.pause(); }).catch(() => {});
  }
  function destroy() {
    if (disposed) return;
    disposed = true; saved = null;
    video.pause();
    if (video.getAttribute('src')) { video.removeAttribute('src'); video.load(); }
    for (const event of ['loadedmetadata', 'loadeddata', 'canplay', 'seeked']) video.removeEventListener(event, sync);
    video.removeEventListener('play', guard);
    signal?.removeEventListener('abort', destroy);
  }
  const guard = () => { if (disposed || !mayPlay()) video.pause(); };
  for (const event of ['loadedmetadata', 'loadeddata', 'canplay', 'seeked']) video.addEventListener(event, sync);
  video.addEventListener('play', guard);
  signal?.addEventListener('abort', destroy, { once: true });
  if (signal?.aborted) destroy();
  return { sync, destroy };
}

export function mountMethodFigure(root){
 if(!root)return;
 root.className='mo-method mo-a';
 const abort=new AbortController(),{signal}=abort;
 const resources=[],controllers=[];let stageResize;let frame=0,time=0,previous=0,drawn=0,visible=false,mode='train',disposed=false,selected=null,hovered=undefined;
 const activePart=()=>hovered===undefined?selected:hovered;
 const reduce=matchMedia('(prefers-reduced-motion: reduce)');
 function diagram(host,key){
  // The model panel has its own stacked layout on phones; deployment keeps the desktop panel, which fits.
  const d=createMethodDiagram(host,{desktopOnly:key!=='routing',compact:true,getHorizontalScale:()=>{
    if(innerWidth<=1100)return 1;
    const width=root.getBoundingClientRect().width;
    const gap=parseFloat(getComputedStyle(root.querySelector('.mo-all-model')).columnGap);
    const available=width-42-gap;
    const fittedAvailable=Math.min(available,Math.max(1000,(innerHeight-390)*1.952)-60);
    return available/fittedAvailable;
  },onRouteMode:next=>{if(key==='routing'){mode=next;selected=2;hovered=undefined;updateFocus()}},onFocus:i=>{selected=i;hovered=undefined;updateFocus()}}); const svg=host.querySelector('svg');
  svg.style.overflow='hidden';svg.setAttribute('aria-label',key==='routing'?'Shared world-action model architecture':'Real-time action chunking');
  // Show only this panel. The diagram rebuilds when the breakpoint changes, so crop again after each resize.
  const crop=()=>{
   const layout=d.getLayout(),p=layout.parts[key==='routing'?2:3];
   svg.setAttribute('viewBox',[p.x,p.y,p.w,p.h].join(' '));
   svg.querySelectorAll('.wd-part').forEach(g=>{g.style.display=g.dataset.part===key?'':'none'});
   svg.querySelector('[data-node="architecture-connections"]').style.display='none';
   const film=host.querySelector('.mo-full-film');
   if(film){const v=layout.videos.execution;film.style.left=`${(v.x-p.x)/p.w*100}%`;film.style.width=`${v.width/p.w*100}%`;}
   return {layout,p};
  };
  crop();
  resources.push({render(t){d.render({time:t,focus:activePart(),still:reduce.matches})},resize(){d.resize();crop()},destroy:()=>d.destroy(),host});
  return {crop};
 }
  root.innerHTML=`<div class="mf-parts mo-parts" role="group" aria-label="Highlight a part of the method"><button class="mf-overview-button" data-focus="all" aria-pressed="true">Full method</button>${METHOD_PARTS.map((p,i)=>`<button data-focus="${i}" aria-pressed="false"><span class="mf-part-index">0${i+1}</span><span>${p.label}</span></button>`).join('')}</div>`+expandedStages()+`<div class="mo-all-model"><div class="mo-full-model"></div><div class="mo-full-deploy"></div></div><p class="mo-caption"></p>`;
  const pulsePath=(d,link,owners,color)=>`<g class="mo-flow" data-flow-link="${link}" data-owners="${owners}"><path d="${d}" fill="none" stroke="none"/><circle class="mo-flow-dot" r="2.4" fill="${color}" stroke="white" stroke-width="1.35" opacity="0"/></g>`;
  const externalPaths=['M240 1V30','M860 1V12Q860 17 855 17H700Q695 17 695 22V30'];
  root.querySelector('.mo-stages').insertAdjacentHTML('beforeend', `<svg class="mo-training-connectors" viewBox="0 0 1100 34" preserveAspectRatio="none" aria-hidden="true">${externalPaths.map((d,i)=>`<path d="${d}" fill="none" stroke="#91acc2" stroke-width="1.3"/>${pulsePath(d,i?'robot-to-model':'latent-to-model',i?'1,2':'0,2',i?'#7eaac3':'#a291c5')}`).join('')}<path d="M236 25l4 5 4 -5 M691 25l4 5 4 -5" fill="none" stroke="#91acc2" stroke-width="1.3"/></svg>`);
  root.querySelector('.mo-transfer i').outerHTML=`<svg class="mo-transfer-arrow" viewBox="0 0 78 22" aria-hidden="true"><path d="M4 11H72m-7 -6 7 6 -7 6" fill="none" stroke="#91acc2" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>${pulsePath('M4 11H72','pretrained-weights','0,1','#7eaac3')}</svg>`;
  let stageFlows=[];
  diagram(root.querySelector('.mo-full-model'),'routing');
  // Keep the full deployment animation and overlay its original execution video.
  const h=root.querySelector('.mo-full-deploy');const deploy=diagram(h,'deploy');h.insertAdjacentHTML('beforeend',`<div class="mo-full-film">${video('execution')}</div>`);
  // Place the film over the slot the diagram reserves for it.
  {const {layout,p}=deploy.crop(),v=layout.videos.execution,pct=n=>`${(n*100).toFixed(2)}%`;
   h.querySelector('.mo-full-film').style.cssText=`left:${pct((v.x-p.x)/p.w)};top:${pct((v.y-p.y)/p.h)};width:${pct(v.width/p.w)};height:${pct(v.height/p.h)};`;}
  const bar=root.querySelector('.mo-parts');
  const buttons=[...bar.querySelectorAll('button')];
  for(const b of buttons){const i=b.dataset.focus==='all'?null:Number(b.dataset.focus);b.onclick=()=>{selected=i;hovered=undefined;updateFocus()};b.onpointerenter=e=>{if(e.pointerType!=='touch'){hovered=i;updateFocus()}};b.onfocus=()=>{hovered=i;updateFocus()};}
  bar.onpointerleave=()=>{hovered=undefined;updateFocus()};bar.onfocusout=e=>{if(!bar.contains(e.relatedTarget)){hovered=undefined;updateFocus()}};
  bar.onkeydown=e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;const i=buttons.indexOf(e.target);if(i<0)return;e.preventDefault();buttons[e.key==='Home'?0:e.key==='End'?buttons.length-1:(i+(e.key==='ArrowRight'?1:-1)+buttons.length)%buttons.length].focus()};
  [root.querySelector('.mo-human'),root.querySelector('.mo-robot')].forEach((card,i)=>{card.setAttribute('tabindex','0');card.setAttribute('role','button');card.onclick=()=>{selected=i;hovered=undefined;updateFocus()};card.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();card.click()}}});
  const updateStageWires=()=>root.querySelectorAll('[data-training-flow]').forEach(body=>{
   const svg=body.querySelector('.mo-stage-wires'),rect=body.getBoundingClientRect();if(!rect.width)return;
   svg.setAttribute('viewBox',`0 0 ${rect.width} ${rect.height}`);
   const box=selector=>{const b=body.querySelector(selector).getBoundingClientRect();return {x:b.left-rect.left,y:b.top-rect.top,w:b.width,h:b.height,cx:b.left-rect.left+b.width/2,bottom:b.bottom-rect.top}};
   const v=box('.mo-stage-video'),id='mo-stage-'+body.dataset.trainingFlow;
   let paths=[];
   if(body.dataset.trainingFlow==='human'){
    const lam=box('.mo-lam'),latent=box('.mo-latent');
    const leftward=v.x>lam.x;
    paths.push(leftward?`M${v.x-2} ${lam.y+lam.h/2} H${lam.x+lam.w+4}`:`M${v.x+v.w+2} ${lam.y+lam.h/2} H${lam.x-4}`,leftward?`M${lam.x-2} ${lam.y+lam.h/2} H${latent.x+latent.w+4}`:`M${lam.x+lam.w+2} ${lam.y+lam.h/2} H${latent.x-4}`);
   }
   svg.innerHTML=`<defs><marker id="${id}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L5 3L0 6" fill="none" stroke="#9caec5" stroke-width="1"/></marker></defs>`+paths.map((d,i)=>`<path d="${d}" fill="none" stroke="#9caec5" stroke-width="1.1" stroke-linejoin="round" marker-end="url(#${id})"/>${pulsePath(d,i?'lam-to-latent':'human-to-lam','0','#a291c5')}`).join('');
   const referenceDots=[...root.querySelectorAll('.mo-full-model .wd-flow-dot')];
   stageFlows=[...root.querySelectorAll('.mo-flow')].map(g=>({path:g.querySelector('path'),dot:g.querySelector('circle'),owners:g.dataset.owners.split(',').map(Number),index:Math.max(0,referenceDots.findIndex(dot=>dot.parentElement.dataset.link===g.dataset.flowLink))}));
  });
  const frostHost=root.querySelector('.mo-lam-frost');const frost=createFrozenMark(frostHost,{x:0,y:0,size:32,variant:'glassSnowflake'});resources.push({host:frostHost,render:t=>frost.render({time:t,still:reduce.matches}),destroy:()=>frost.destroy()});
  stageResize=new ResizeObserver(updateStageWires);root.querySelectorAll('[data-training-flow]').forEach(e=>stageResize.observe(e));updateStageWires();
  resources.push({host:root,render(t){stageFlows.forEach(flow=>{
   const active=activePart()===null||flow.owners.includes(activePart());
   flow.dot.style.opacity=active&&!reduce.matches?'.8':'0';
   if(!active||reduce.matches)return;
   flow.length??=flow.path.getTotalLength();
   const point=flow.path.getPointAtLength(flow.length*sampleMethodFlow(t,flow.index));
   flow.dot.setAttribute('cx',point.x);flow.dot.setAttribute('cy',point.y);
  });},destroy(){}});
  updateFocus();
 function updateFocus(){
  const active=activePart();root.dataset.focus=active===null?'all':String(active);
  root.querySelectorAll('.mo-parts button').forEach(b=>{const i=b.dataset.focus==='all'?null:Number(b.dataset.focus);b.classList.toggle('is-active',i===active);b.setAttribute('aria-pressed',String(i===selected))});
  [root.querySelector('.mo-human'),root.querySelector('.mo-robot'),root.querySelector('.mo-full-model'),root.querySelector('.mo-full-deploy')].forEach((e,i)=>{e.classList.toggle('mo-highlight',active===i);e.classList.toggle('mo-context',active!==null&&active!==i)});
  const captions=[
   'A frozen latent action model encodes consecutive human-video frames into latent actions. Pretraining jointly predicts these actions and future video.',
   'Robot demonstrations adapt the shared WAM to whole-body control, using observed video, instructions and robot state to predict robot actions.',
   mode==='infer'?'The same checkpoint supports two inference modes: joint inference generates future video and actions; action-only inference predicts actions without generating future video. Both use observed context, instructions and robot state.':'During training, each microbatch samples whether action queries can access noisy future-video tokens, with p = 0.5. Both routes retain observed context and the video and action losses.',
   'At deployment, the model predicts actions from observations, instructions and robot state without generating future video. Real-time chunking predicts 24 actions and replans every 12, providing a continuous 30 Hz command stream for the hands, neck and SONIC body controller.'];root.querySelector('.mo-caption').textContent=active===null?'WE-Dream is a 16B world-action model pretrained on human video with latent actions and post-trained for whole-body robot control. Routed attention retains video supervision during training and enables action-only deployment.':captions[active];draw();
 }
 function videoVisible(video){
  const box=video.getBoundingClientRect();
  return box.width>0 && box.height>0 && Math.min(box.bottom,innerHeight)-Math.max(box.top,0)>box.height*.25;
 }
 for(const video of root.querySelectorAll('video')){
  controllers.push(createMethodVideoController(video,{
   mayPlay:()=>!disposed&&visible&&!document.hidden&&!reduce.matches&&videoVisible(video),
   shouldSuspend:()=>document.hidden||!visible||!videoVisible(video),signal,
  }));
 }
 const syncVideos=()=>controllers.forEach(c=>c.sync());
 function draw(){for(const resource of resources){if(resource.host.getBoundingClientRect().width>0)resource.render(time)}}
 function tick(now){
  frame=0;if(disposed||!visible||document.hidden||reduce.matches){previous=0;return;}
  time+=previous?Math.min(now-previous,100):0;previous=now;
  if(now-drawn>=1000/30){draw();drawn=now;}
  frame=requestAnimationFrame(tick);
 }
 function sync(){
  if(disposed)return;
  syncVideos();draw();
  if(!visible||document.hidden||reduce.matches){cancelAnimationFrame(frame);frame=0;previous=0;}
  else if(!frame){previous=0;frame=requestAnimationFrame(tick);}
 }
 const observer=new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;sync()});observer.observe(root);
 document.addEventListener('visibilitychange',sync,{signal});
 reduce.addEventListener('change',sync,{signal});
 window.addEventListener('scroll',()=>{if(visible)syncVideos()},{signal,passive:true});
 window.addEventListener('resize',()=>{resources.forEach(r=>r.resize?.());sync()},{signal});
 sync();
 return {
  selectStage(key){const index=key==='all'?null:METHOD_PARTS.findIndex(part=>part.key===key);if(index===null||index>=0){selected=index;hovered=undefined;updateFocus();draw();}},
  destroy(){disposed=true;abort.abort();stageResize?.disconnect();cancelAnimationFrame(frame);observer.disconnect();controllers.forEach(c=>c.destroy());resources.forEach(r=>r.destroy());root.replaceChildren();root.classList.remove('mo-method','mo-a');}
 };
}
