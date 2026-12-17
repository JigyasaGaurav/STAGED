(function(){
const S=JSON.parse(document.getElementById('state').textContent);
const $=id=>document.getElementById(id);
const NS='http://www.w3.org/2000/svg';
const COL={go:'go',running:'running',parked:'parked','no-go':'nogo',proposed:'proposed',queued:'queued'};
const LABEL={go:'go',running:'running',parked:'parked','no-go':'no-go',proposed:'proposed',queued:'queued'};
const REDUCED=matchMedia('(prefers-reduced-motion: reduce)').matches;
function el(tag,attrs,text){const e=document.createElement(tag);for(const k in attrs||{})e.setAttribute(k,attrs[k]);
 if(text!=null)e.textContent=text;return e}
function sv(tag,attrs,text){const e=document.createElementNS(NS,tag);for(const k in attrs||{})e.setAttribute(k,attrs[k]);
 if(text!=null)e.textContent=text;return e}
function cut(s,n){s=String(s||'');return s.length>n?s.slice(0,n-1)+'…':s}
function colorVars(e,d){const c=COL[d]||'proposed';e.style.setProperty('--c','var(--'+c+')');
 e.style.setProperty('--cb','var(--'+c+'-bg)')}
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
// Preferences persist per browser; storage can be unavailable (sandboxed frames), so fail quietly.
// Keep the existing browser preferences after the project's rename.
const PREF_KEY='tracker:'+(S.project==='STAGED'?'Sparse':S.project);
let pref={};try{pref=JSON.parse(localStorage.getItem(PREF_KEY)||'{}')||{}}catch(_){pref={}}
// Capture can fail (e.g. the pointer already ended); interaction must still work without it.
function capture(e,id){try{e.setPointerCapture(id)}catch(_){}}
function save(){try{localStorage.setItem(PREF_KEY,JSON.stringify(pref))}catch(_){}}

// ------------------------------------------------------------------ header and legend
$('pname').textContent=S.project;
$('gen').textContent=S.generated.replace('T',' ');
$('days').textContent=S.days_left+' days to '+S.deadline;
const cp=S.checkpoint||{};
$('step').textContent=(cp.idea_id?cp.idea_id+' · ':'')+(cp.step||'unknown');
const real=S.nodes.filter(n=>!n.ghost),nGhost=S.nodes.length-real.length;
$('counts').textContent=real.length+' ideas, '+nGhost+' queued';
const lg=$('legend');
for(const d of ['go','running','parked','no-go','proposed','queued']){const s=el('span',{},LABEL[d]);
 s.style.setProperty('--c','var(--'+COL[d]+')');if(d==='queued')s.className='lq';lg.appendChild(s)}

// ------------------------------------------------------------------ tree structure
const byId={};S.nodes.forEach(n=>byId[n.id]=n);
const par={};S.nodes.forEach(n=>par[n.id]=byId[n.parent]?n.parent:null);
for(const id of Object.keys(par)){ // break parent cycles the same way the builder does
 const seen=new Set([id]);let c=par[id];while(c!=null&&!seen.has(c)){seen.add(c);c=par[c]}if(c!=null)par[id]=null}
const kids={};S.nodes.forEach(n=>kids[n.id]=[]);const roots=[];
S.nodes.forEach(n=>(par[n.id]==null?roots:kids[par[n.id]]).push(n.id));
const collapsed=new Set((pref.collapsed||[]).filter(id=>byId[id]));
let showQ=pref.showQ!=null?!!pref.showQ:nGhost<=8; // many queued ideas swamp the tree: hidden by default
const eligible=id=>showQ||!byId[id].ghost;
function ancestors(id){const a=[];let c=par[id];while(c!=null){a.push(c);c=par[c]}return a}
function hiddenCount(id){let k=0;const st=[...kids[id]];while(st.length){const c=st.pop();if(!eligible(c))continue;k++;st.push(...kids[c])}return k}

// Tidy top-down layout over the visible nodes (leaves take consecutive slots, parents centre over children).
const W=172,H=54,GX=18,GY=50,PAD=40;
let pos={},bounds={x:0,y:0,w:1,h:1};
function layout(){
 pos={};let slot=0;
 const place=(id,d)=>{const ks=collapsed.has(id)?[]:kids[id].filter(eligible);let x;
  if(!ks.length){x=slot;slot+=1}else{const xs=ks.map(k=>place(k,d+1));x=(xs[0]+xs[xs.length-1])/2}
  pos[id]={x:x*(W+GX),y:d*(H+GY)};return x};
 roots.filter(eligible).forEach(r=>place(r,0));
 let x1=Infinity,y1=Infinity,x2=-Infinity,y2=-Infinity;
 for(const id in pos){const p=pos[id];x1=Math.min(x1,p.x);y1=Math.min(y1,p.y);x2=Math.max(x2,p.x+W);y2=Math.max(y2,p.y+H)}
 if(x1===Infinity){x1=y1=0;x2=W;y2=H}
 bounds={x:x1-PAD,y:y1-PAD,w:x2-x1+2*PAD,h:y2-y1+2*PAD+14}}

// ------------------------------------------------------------------ camera
const svg=$('tree'),canvas=$('canvas'),world=sv('g');svg.appendChild(world);
const ge=sv('g'),gn=sv('g');world.appendChild(ge);world.appendChild(gn);
let cam={k:1,x:0,y:0},anim=0;
const KMIN=0.05,KMAX=2.5;
const view=()=>({w:canvas.clientWidth||1,h:canvas.clientHeight||1});
function apply(){world.setAttribute('transform',`translate(${cam.x},${cam.y}) scale(${cam.k})`);
 svg.classList.toggle('far',cam.k<0.45);$('zlevel').textContent=Math.round(cam.k*100)+'%';drawMiniView()}
function animTo(t,ms){cancelAnimationFrame(anim);if(REDUCED||!ms){cam=t;apply();return}
 const s={...cam},t0=performance.now();
 const step=()=>{let p=Math.min(1,(performance.now()-t0)/ms);p=1-Math.pow(1-p,3);
  cam={k:s.k+(t.k-s.k)*p,x:s.x+(t.x-s.x)*p,y:s.y+(t.y-s.y)*p};apply();if(p<1)anim=requestAnimationFrame(step)};
 anim=requestAnimationFrame(step)}
function zoomAt(f,sx,sy,ms){const k=clamp(cam.k*f,KMIN,KMAX),r=k/cam.k;
 animTo({k,x:sx-(sx-cam.x)*r,y:sy-(sy-cam.y)*r},ms)}
function fitScale(){const v=view();return clamp(Math.min(v.w/bounds.w,v.h/bounds.h),KMIN,1.2)}
function fit(ms){const v=view(),k=fitScale();
 animTo({k,x:(v.w-bounds.w*k)/2-bounds.x*k,y:Math.max(0,(v.h-bounds.h*k)/2)-bounds.y*k},ms)}
function centerOn(id,k,ms){const p=pos[id];if(!p)return;const v=view();k=k||cam.k;
 animTo({k,x:v.w/2-(p.x+W/2)*k,y:v.h/2.6-(p.y+H/2)*k},ms)}
function onScreen(id,m){const p=pos[id];if(!p)return false;const v=view();
 const x=cam.x+p.x*cam.k,y=cam.y+p.y*cam.k;return x>=m&&y>=m&&x+W*cam.k<=v.w-m&&y+H*cam.k<=v.h-m}
function reveal(id){ // bring a node into a readable view without jumping around needlessly
 if(cam.k<0.45)centerOn(id,0.85,320);else if(!onScreen(id,24))centerOn(id,cam.k,320)}

// ------------------------------------------------------------------ rendering
let nodeEls={},selected=null;
function render(){
 layout();ge.textContent='';gn.textContent='';nodeEls={};
 for(const id in pos){const pid=par[id];if(pid==null||!pos[pid])continue;const a=pos[pid],b=pos[id];
  const x1=a.x+W/2,y1=a.y+H,x2=b.x+W/2,y2=b.y,my=(y1+y2)/2;
  ge.appendChild(sv('path',{d:`M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}`,
   class:'edge'+(byId[id].ghost?' ghost':''),'data-to':id}))}
 for(const id in pos){const n=byId[id],p=pos[id];
  const g=sv('g',{class:'node d-'+n.decision,transform:`translate(${p.x},${p.y})`,tabindex:'-1',role:'button',
   'aria-label':n.id+': '+n.title+' ('+n.decision+')','data-id':id});
  g.appendChild(sv('title',{},n.id+' — '+n.title+' ('+n.decision+')'));
  g.appendChild(sv('rect',{class:'box',width:W,height:H,rx:8}));
  g.appendChild(sv('text',{x:10,y:17,class:'nid'},cut(n.id,26)));
  g.appendChild(sv('text',{x:10,y:33,class:'ttl'},cut(n.title,27)));
  if(n.headline)g.appendChild(sv('text',{x:10,y:47,class:'badge'},cut(n.headline,30)));
  else if(n.ghost)g.appendChild(sv('text',{x:10,y:47,class:'badge'},'queued idea'));
  g.appendChild(sv('text',{x:W/2,y:H/2+11,class:'big'},cut(n.id.split('-')[0],6)));
  const vk=kids[id].filter(eligible).length;
  if(vk){const isC=collapsed.has(id),lab=isC?'+'+hiddenCount(id):'−',cw=isC?10+lab.length*6.5:20;
   const c=sv('g',{class:'chip',transform:`translate(${W/2-cw/2},${H-1})`,'data-chip':id});
   c.appendChild(sv('title',{},isC?'Show '+hiddenCount(id)+' hidden ideas':'Collapse this branch'));
   c.appendChild(sv('rect',{width:cw,height:15,rx:7.5}));c.appendChild(sv('text',{x:cw/2,y:11},lab));g.appendChild(c)}
  gn.appendChild(g);nodeEls[id]=g}
 markSelection();markSearch();drawMini()}
function toggle(id,force){const c=force!=null?force:!collapsed.has(id);
 if(c)collapsed.add(id);else collapsed.delete(id);pref.collapsed=[...collapsed];save();
 const before=pos[id];render();const after=pos[id];
 if(before&&after){cam.x+=(before.x-after.x)*cam.k;cam.y+=(before.y-after.y)*cam.k;apply()} // keep the toggled node still
 if(selected&&!pos[selected])select(id,{push:false})}
function ensureShown(id){let changed=false;if(byId[id].ghost&&!showQ){setQueued(true,false);changed=true}
 for(const a of ancestors(id))if(collapsed.has(a)){collapsed.delete(a);changed=true}
 if(changed){pref.collapsed=[...collapsed];save();render()}}
function markSelection(){const anc=new Set(selected?ancestors(selected):[]);
 for(const id in nodeEls){nodeEls[id].classList.toggle('sel',id===selected);nodeEls[id].classList.toggle('anc',anc.has(id))}
 ge.querySelectorAll('path').forEach(p=>{const t=p.getAttribute('data-to');
  p.classList.toggle('path',t===selected?anc.size>0:anc.has(t))})}

// ------------------------------------------------------------------ minimap
const mini=$('mini');let miniView=null;
function drawMini(){mini.textContent='';
 mini.setAttribute('viewBox',`${bounds.x} ${bounds.y} ${bounds.w} ${bounds.h}`);
 mini.setAttribute('preserveAspectRatio','xMidYMid meet');
 for(const id in pos){const r=sv('rect',{class:'m',x:pos[id].x,y:pos[id].y,width:W,height:H,rx:10});
  const c=COL[byId[id].decision]||'proposed';r.style.fill=id===selected?'var(--accent)':'var(--'+c+')';mini.appendChild(r)}
 miniView=sv('rect',{class:'view',rx:6});mini.appendChild(miniView);drawMiniView()}
function drawMiniView(){if(!miniView)return;const v=view();
 const x=-cam.x/cam.k,y=-cam.y/cam.k,w=v.w/cam.k,h=v.h/cam.k;
 miniView.setAttribute('x',x);miniView.setAttribute('y',y);miniView.setAttribute('width',w);miniView.setAttribute('height',h);
 // the minimap only helps when part of the tree is off screen
 const tol=0.02*Math.max(bounds.w,bounds.h);
 mini.hidden=x<=bounds.x+tol&&y<=bounds.y+tol&&x+w>=bounds.x+bounds.w-tol&&y+h>=bounds.y+bounds.h-tol}
function miniJump(ev,ms){const r=mini.getBoundingClientRect(),s=Math.min(r.width/bounds.w,r.height/bounds.h);
 const ox=(r.width-bounds.w*s)/2,oy=(r.height-bounds.h*s)/2;
 const wx=bounds.x+(ev.clientX-r.left-ox)/s,wy=bounds.y+(ev.clientY-r.top-oy)/s,v=view();
 animTo({k:cam.k,x:v.w/2-wx*cam.k,y:v.h/2-wy*cam.k},ms)}
let miniDrag=false;
mini.addEventListener('pointerdown',ev=>{miniDrag=true;capture(mini,ev.pointerId);miniJump(ev,200);ev.stopPropagation()});
mini.addEventListener('pointermove',ev=>{if(miniDrag)miniJump(ev,0)});
mini.addEventListener('pointerup',()=>{miniDrag=false});

// ------------------------------------------------------------------ pointer: pan, pinch, wheel, click
const pts=new Map();let gesture=null,moved=false,lastToggle=0;
function local(ev){const r=svg.getBoundingClientRect();return{x:ev.clientX-r.left,y:ev.clientY-r.top}}
svg.addEventListener('pointerdown',ev=>{if(ev.button>0)return;capture(svg,ev.pointerId);
 cancelAnimationFrame(anim);pts.set(ev.pointerId,local(ev));moved=false;startGesture()});
function startGesture(){const p=[...pts.values()];
 if(p.length===1)gesture={type:'pan',p0:p[0],c0:{...cam}};
 else if(p.length===2)gesture={type:'pinch',d0:Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y)||1,
  m0:{x:(p[0].x+p[1].x)/2,y:(p[0].y+p[1].y)/2},c0:{...cam}}}
svg.addEventListener('pointermove',ev=>{if(!pts.has(ev.pointerId)||!gesture)return;pts.set(ev.pointerId,local(ev));
 const p=[...pts.values()];
 if(gesture.type==='pan'){const dx=p[0].x-gesture.p0.x,dy=p[0].y-gesture.p0.y;
  if(!moved&&Math.hypot(dx,dy)<4)return;moved=true;svg.classList.add('drag');
  cam={k:gesture.c0.k,x:gesture.c0.x+dx,y:gesture.c0.y+dy};apply()}
 else if(p.length>=2){moved=true;const d=Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y),m={x:(p[0].x+p[1].x)/2,y:(p[0].y+p[1].y)/2};
  const c=gesture.c0,k=clamp(c.k*d/gesture.d0,KMIN,KMAX),r=k/c.k;
  cam={k,x:m.x-(gesture.m0.x-c.x)*r,y:m.y-(gesture.m0.y-c.y)*r};apply()}});
function endPointer(ev){if(!pts.has(ev.pointerId))return;pts.delete(ev.pointerId);svg.classList.remove('drag');
 if(!pts.size){gesture=null;if(!moved&&ev.type==='pointerup')click(ev)}else startGesture()}
svg.addEventListener('pointerup',endPointer);svg.addEventListener('pointercancel',endPointer);
function click(ev){const t=document.elementFromPoint(ev.clientX,ev.clientY);if(!t)return;
 const chip=t.closest('[data-chip]');if(chip){const now=Date.now(); // a double-click must not undo its own toggle
  if(now-lastToggle>350){lastToggle=now;toggle(chip.getAttribute('data-chip'))}return}
 const g=t.closest('.node');if(g){select(g.getAttribute('data-id'),{open:true});svg.focus({preventScroll:true})}}
svg.addEventListener('dblclick',ev=>{const g=ev.target.closest&&ev.target.closest('.node');const l=local(ev);
 if(g&&!ev.target.closest('[data-chip]'))centerOn(g.getAttribute('data-id'),Math.max(cam.k,1),300);
 else if(!g)zoomAt(1.6,l.x,l.y,250)});
svg.addEventListener('wheel',ev=>{ev.preventDefault();const l=local(ev);
 // Pinch (ctrl+wheel) and notched mouse wheels zoom; two-finger trackpad scrolling pans.
 const notched=ev.deltaMode===1||(ev.deltaX===0&&Math.abs(ev.deltaY)>=50&&Number.isInteger(ev.deltaY));
 if(ev.ctrlKey||ev.metaKey||notched){const dy=ev.deltaMode===1?ev.deltaY*33:ev.deltaY;
  cancelAnimationFrame(anim);zoomAt(Math.exp(-dy*(ev.ctrlKey?0.01:0.0018)),l.x,l.y,0)}
 else{cancelAnimationFrame(anim);cam={...cam,x:cam.x-ev.deltaX,y:cam.y-ev.deltaY};apply()}
 hideHint()},{passive:false});
let hintT=setTimeout(hideHint,9000);function hideHint(){clearTimeout(hintT);$('hint').classList.add('gone')}

// ------------------------------------------------------------------ keyboard
function sameDepth(id,dir){const p=pos[id];let best=null,bd=Infinity;
 for(const o in pos){const q=pos[o];if(q.y!==p.y||o===id)continue;const d=(q.x-p.x)*dir;if(d>0&&d<bd){bd=d;best=o}}return best}
svg.addEventListener('keydown',ev=>{if(ev.altKey||ev.ctrlKey||ev.metaKey)return;const v=view();let nx=null;
 const cur=selected&&pos[selected]?selected:null;
 switch(ev.key){
  case 'ArrowUp':if(cur)nx=par[cur];break;
  case 'ArrowDown':if(cur){if(collapsed.has(cur))toggle(cur,false);nx=kids[cur].filter(eligible)[0]||null}break;
  case 'ArrowLeft':if(cur)nx=sameDepth(cur,-1);break;
  case 'ArrowRight':if(cur)nx=sameDepth(cur,1);break;
  case 'Enter':case ' ':if(cur){openPanel(true);showTab('idea')}break;
  case 'x':case 'X':if(cur&&kids[cur].filter(eligible).length)toggle(cur);break;
  case '+':case '=':zoomAt(1.25,v.w/2,v.h/2,180);break;
  case '-':case '_':zoomAt(0.8,v.w/2,v.h/2,180);break;
  case '0':fit(300);break;
  case 'c':if(cur)centerOn(cur,Math.max(cam.k,0.85),300);break;
  default:return}
 ev.preventDefault();hideHint();if(nx)select(nx,{push:false})});
document.addEventListener('keydown',ev=>{const typing=/INPUT|TEXTAREA/.test(document.activeElement&&document.activeElement.tagName);
 if(ev.ctrlKey||ev.metaKey||ev.altKey)return;
 if(ev.key==='/'&&!typing){ev.preventDefault();$('search').focus();$('search').select()}
 else if(ev.key==='Escape'&&!typing&&!document.fullscreenElement){openPanel(false)}
 else if(!typing&&(ev.key==='f'||ev.key==='p')){ev.preventDefault();
  if(ev.key==='f')fullscreen();else openPanel(work.classList.contains('closed'))}});

// ------------------------------------------------------------------ search
const search=$('search');let hits=[],hitIdx=-1;
function markSearch(){const on=hits.length>0||search.value.trim()!=='';svg.classList.toggle('searching',on);
 const hs=new Set(hits);for(const id in nodeEls)nodeEls[id].classList.toggle('hit',hs.has(id))}
function runSearch(){const q=search.value.trim().toLowerCase();hitIdx=-1;
 hits=q?S.nodes.filter(n=>(n.id+' '+n.title+' '+(n.branch||'')).toLowerCase().includes(q)).map(n=>n.id):[];
 $('hits').textContent=q?(hits.length?hits.length+' found · Enter to step':'no match'):'';markSearch()}
search.addEventListener('input',runSearch);
search.addEventListener('keydown',ev=>{
 if(ev.key==='Enter'&&hits.length){ev.preventDefault();hitIdx=(hitIdx+(ev.shiftKey?-1:1)+hits.length)%hits.length;
  const id=hits[hitIdx];ensureShown(id);markSearch();select(id,{open:true});
  $('hits').textContent=(hitIdx+1)+' of '+hits.length+' · Enter for next'}
 else if(ev.key==='Escape'){search.value='';runSearch();svg.focus({preventScroll:true})}});

// ------------------------------------------------------------------ toolbar
const v0=()=>view();
$('zin').onclick=()=>{const v=v0();zoomAt(1.25,v.w/2,v.h/2,180)};
$('zout').onclick=()=>{const v=v0();zoomAt(0.8,v.w/2,v.h/2,180)};
$('zlevel').onclick=()=>{const v=v0();zoomAt(1/cam.k,v.w/2,v.h/2,220)};
$('zfit').onclick=()=>fit(320);
$('zsel').onclick=()=>{if(selected)centerOn(selected,Math.max(cam.k,0.85),320)};
function setQueued(on,rerender){showQ=on;pref.showQ=on;save();const b=$('tqueued');b.setAttribute('aria-pressed',String(on));
 b.textContent=(on?'hide':'show')+' queued ('+nGhost+')';if(rerender!==false){render();if(selected&&!pos[selected])select(par[selected]||roots[0],{push:false})}}
$('tqueued').onclick=()=>setQueued(!showQ);if(!nGhost)$('tqueued').hidden=true;
$('texpand').onclick=()=>{collapsed.clear();pref.collapsed=[];save();render();fit(320)};
const work=$('work');
function fullscreen(){const fs=document.fullscreenElement;
 if(fs)document.exitFullscreen();else if(work.requestFullscreen)work.requestFullscreen().catch(()=>{})}
document.addEventListener('fullscreenchange',()=>$('tfull').setAttribute('aria-pressed',String(!!document.fullscreenElement)));
$('tfull').onclick=fullscreen;if(!document.fullscreenEnabled)$('tfull').hidden=true;

// ------------------------------------------------------------------ side panel: open/close, resize, tabs
const narrow=matchMedia('(max-width: 820px)');
function openPanel(on){work.classList.toggle('closed',!on);$('tpanel').setAttribute('aria-pressed',String(on));
 pref.open=on;save()}
$('tpanel').onclick=()=>openPanel(work.classList.contains('closed'));
$('pclose').onclick=()=>{openPanel(false);svg.focus({preventScroll:true})};
const PW_DEF=440;
function setPW(px){const max=Math.max(300,work.clientWidth-260);px=clamp(px,280,max);
 work.style.setProperty('--pw',px+'px');pref.pw=px;$('splitter').setAttribute('aria-valuenow',String(Math.round(px)))}
function setTH(px){const max=Math.max(160,work.clientHeight-140);px=clamp(px,140,max);
 work.style.setProperty('--th',px+'px');pref.th=px}
$('pwide').onclick=()=>{const w=work.clientWidth;setPW((pref.pw||PW_DEF)<w*0.5?Math.round(w*0.62):PW_DEF);save()};
const sp=$('splitter');let spDrag=false;
sp.addEventListener('pointerdown',ev=>{spDrag=true;sp.classList.add('drag');capture(sp,ev.pointerId);ev.preventDefault()});
sp.addEventListener('pointermove',ev=>{if(!spDrag)return;const r=work.getBoundingClientRect();
 if(narrow.matches)setTH(ev.clientY-r.top);else setPW(r.right-ev.clientX)});
sp.addEventListener('pointerup',()=>{spDrag=false;sp.classList.remove('drag');save()});
sp.addEventListener('dblclick',()=>{if(narrow.matches){work.style.removeProperty('--th');delete pref.th}else setPW(PW_DEF);save()});
sp.addEventListener('keydown',ev=>{const s=ev.shiftKey?80:24;
 if(narrow.matches){const h=$('treepane').clientHeight;if(ev.key==='ArrowUp')setTH(h-s);else if(ev.key==='ArrowDown')setTH(h+s);else return}
 else{const w=$('panel').clientWidth;if(ev.key==='ArrowLeft')setPW(w+s);else if(ev.key==='ArrowRight')setPW(w-s);else return}
 ev.preventDefault();save()});
function syncSplitter(){sp.setAttribute('aria-orientation',narrow.matches?'horizontal':'vertical');
 sp.setAttribute('aria-label',narrow.matches?'Resize tree height':'Resize side panel')}
narrow.addEventListener('change',syncSplitter);syncSplitter();
const TABS=['idea','log','daily'];
function showTab(t){for(const x of TABS){$('tab-'+x).setAttribute('aria-selected',String(x===t));$('tab-'+x).tabIndex=x===t?0:-1;
 $('pane-'+x).hidden=x!==t}pref.tab=t;save()}
TABS.forEach((t,i)=>{const b=$('tab-'+t);b.onclick=()=>{showTab(t);$('pscroll').scrollTop=0};
 b.addEventListener('keydown',ev=>{const d=ev.key==='ArrowRight'?1:ev.key==='ArrowLeft'?-1:0;if(!d)return;
  const n=TABS[(i+d+TABS.length)%TABS.length];showTab(n);$('tab-'+n).focus()})});

// ------------------------------------------------------------------ idea details
function sec(title,text){if(text==null||text==='')return null;const d=el('div',{class:'sec'});
 d.appendChild(el('h3',{},title));d.appendChild(el('p',{},String(text)));return d}
function fmt(v){if(Array.isArray(v))return '['+v.map(fmt).join(', ')+']';
 if(typeof v==='number')return Number.isInteger(v)?String(v):String(+v.toPrecision(4));
 if(v&&typeof v==='object')return JSON.stringify(v);return v==null?'':String(v)}
function navLink(id){const b=el('button',{class:'link'},id);b.onclick=()=>{ensureShown(id);select(id,{open:true})};return b}
function renderDetails(n){
 const p=$('pbody');p.textContent='';
 const crumbs=el('div',{class:'crumbs muted'});const anc=ancestors(n.id).reverse();
 anc.forEach(a=>{crumbs.appendChild(navLink(a));crumbs.appendChild(document.createTextNode(' › '))});
 crumbs.appendChild(el('span',{},n.id));p.appendChild(crumbs);
 const top=el('div');const pill=el('span',{class:'pill'},LABEL[n.decision]||n.decision);colorVars(pill,n.decision);
 top.appendChild(pill);p.appendChild(top);
 p.appendChild(el('div',{class:'pt'},n.title));
 const kv=el('dl',{class:'kv'});
 const rows=[['created',n.created],['origin',n.origin],['operator',n.operator],
  ['branch',n.branch],['commit',n.commit],['agent doc',n.agent_doc_path],['note',n.note_path]];
 for(const k in (n.extra||{}))rows.push([k,fmt(n.extra[k])]);
 const ch=kids[n.id];
 for(const [k,v] of rows){if(v==null||v==='')continue;kv.appendChild(el('dt',{},k));
  const dd=el('dd');if(k==='agent doc'||k==='note'||k==='branch'||k==='commit')dd.appendChild(el('code',{},v));
  else dd.textContent=v;kv.appendChild(dd)}
 if(ch.length){kv.appendChild(el('dt',{},'children'));const dd=el('dd');
  ch.forEach((c,i)=>{if(i)dd.appendChild(document.createTextNode(' '));dd.appendChild(navLink(c))});kv.appendChild(dd)}
 p.appendChild(kv);
 for(const [t,v] of [['Hypothesis',n.hypothesis],['Method',n.method],['Finding',n.finding]]){const s=sec(t,v);if(s)p.appendChild(s)}
 if(!n.ghost){const d=el('div',{class:'decision'});colorVars(d,n.decision);
  d.appendChild(el('strong',{},'Decision: '+(LABEL[n.decision]||n.decision)));
  if(n.decided_on)d.appendChild(el('span',{class:'muted'},' · '+n.decided_on));
  const c=(n.comments||{}).decision;if(c)d.appendChild(el('div',{},c));
  d.appendChild(el('div',{class:n.rationale?'':'muted'},n.rationale?'Rationale: '+n.rationale:'No rationale recorded yet.'));
  p.appendChild(d)}
 const mk=Object.keys(n.metrics||{});
 if(mk.length){const s=el('div',{class:'sec'});s.appendChild(el('h3',{},'Metrics'));
  const cols=[];mk.forEach(k=>Object.keys(n.metrics[k]).forEach(c=>{if(!cols.includes(c))cols.push(c)}));
  const w=el('div',{class:'tbl'}),t=el('table'),hr=el('tr');hr.appendChild(el('th',{},'metric'));
  cols.forEach(c=>hr.appendChild(el('th',{},c)));const th=el('thead');th.appendChild(hr);t.appendChild(th);
  const tb=el('tbody');for(const k of mk){const r=el('tr');r.appendChild(el('td',{},k));
   cols.forEach(c=>r.appendChild(el('td',{class:'num'},fmt(n.metrics[k][c]))));tb.appendChild(r)}
  t.appendChild(tb);w.appendChild(t);s.appendChild(w);p.appendChild(s)}
 if((n.experiments||[]).length){const s=el('div',{class:'sec'});s.appendChild(el('h3',{},'Experiments'));
  const ul=el('ul',{class:'exp'});for(const e of n.experiments){const li=el('li');
   li.appendChild(el('code',{},e.results_dir||'(no results_dir)'));
   const bits=[];if(e.config)bits.push('config '+e.config);if(e.seeds)bits.push('seeds '+fmt(e.seeds));
   if(e.hardware)bits.push(e.hardware);if(bits.length)li.appendChild(el('div',{class:'muted'},bits.join(' · ')));
   ul.appendChild(li)}s.appendChild(ul);p.appendChild(s)}
 for(const w of (n.problems||[]))p.appendChild(el('div',{class:'warn'},'Input problem: '+w));
 if(n.note_html){const d=el('div',{class:'note'});d.innerHTML=n.note_html;p.appendChild(d)}}

function select(id,o){o=o||{};const n=byId[id];if(!n)return;ensureShown(id);
 const changed=selected!==id;selected=id;markSelection();drawMini();
 const h='#'+encodeURIComponent(id);
 if(location.hash!==h){if(o.push===false)history.replaceState(null,'',h);else history.pushState(null,'',h)}
 if(changed){renderDetails(n);if(!$('pane-idea').hidden)$('pscroll').scrollTop=0}
 if(o.open){openPanel(true);showTab('idea')}
 nodeEls[id]&&nodeEls[id].setAttribute('tabindex','0');
 if(!o.noReveal)requestAnimationFrame(()=>reveal(id))}
addEventListener('popstate',()=>{const id=decodeURIComponent(location.hash.slice(1));if(byId[id])select(id,{push:false})});

// ------------------------------------------------------------------ timeline and daily summary
const ol=$('log');
if(!S.log.length)ol.appendChild(el('li',{class:'muted'},'No events logged.'));
for(const e of S.log){const li=el('li');li.appendChild(el('time',{datetime:e.time},e.time.replace('T',' ')));
 li.appendChild(el('span',{class:'who'},e.who+': '));li.appendChild(document.createTextNode(e.text));ol.appendChild(li)}
if(S.daily){$('dname').textContent=S.daily.name;$('daily').innerHTML=S.daily.html}
else $('daily').textContent='No daily summary yet.';

// ------------------------------------------------------------------ start
// Keep the world point at the centre of the tree pane fixed when the pane changes size
// (window resize, splitter drag, panel open/close), so the view never jumps.
let last=view();
new ResizeObserver(()=>{const v=view();if(v.w===last.w&&v.h===last.h)return;
 cam.x+=(v.w-last.w)/2;cam.y+=(v.h-last.h)/2;last=v;apply()}).observe(canvas);
if(pref.pw)setPW(pref.pw);if(pref.th)work.style.setProperty('--th',pref.th+'px');
openPanel(pref.open!==false);showTab(TABS.includes(pref.tab)?pref.tab:'idea');setQueued(showQ,false);
render();
const want=decodeURIComponent(location.hash.slice(1));
const first=byId[want]?want:(byId[cp.idea_id]?cp.idea_id:(real.length?real[real.length-1].id:S.nodes[0]&&S.nodes[0].id));
last=view();
if(first){select(first,{push:false,noReveal:true})}
// Start fitted when the whole tree stays readable; otherwise start at a readable zoom on the current idea.
if(fitScale()>=0.55||!first)fit(0);else centerOn(first,0.85,0);
})();
