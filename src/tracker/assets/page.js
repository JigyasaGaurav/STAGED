(function(){
const S=JSON.parse(document.getElementById('state').textContent);
const $=id=>document.getElementById(id);
const NS='http://www.w3.org/2000/svg';
const COL={go:'go',running:'running',parked:'parked','no-go':'nogo',proposed:'proposed',queued:'queued'};
const LABEL={go:'go',running:'running',parked:'parked','no-go':'no-go',proposed:'proposed',queued:'queued'};
function el(tag,attrs,text){const e=document.createElement(tag);for(const k in attrs||{})e.setAttribute(k,attrs[k]);
 if(text!=null)e.textContent=text;return e}
function sv(tag,attrs,text){const e=document.createElementNS(NS,tag);for(const k in attrs||{})e.setAttribute(k,attrs[k]);
 if(text!=null)e.textContent=text;return e}
function cut(s,n){s=String(s||'');return s.length>n?s.slice(0,n-1)+'…':s}
function colorVars(e,d){const c=COL[d]||'proposed';e.style.setProperty('--c','var(--'+c+')');
 e.style.setProperty('--cb','var(--'+c+'-bg)')}

// header
$('pname').textContent=S.project;
$('gen').textContent=S.generated.replace('T',' ');
$('days').textContent=S.days_left+' days to '+S.deadline;
const cp=S.checkpoint||{};
$('step').textContent=(cp.idea_id?cp.idea_id+' · ':'')+(cp.step||'unknown');
const real=S.nodes.filter(n=>!n.ghost);
$('counts').textContent=real.length+' ideas, '+(S.nodes.length-real.length)+' queued';

// legend
const lg=$('legend');
for(const d of ['go','running','parked','no-go','proposed','queued']){const s=el('span',{},LABEL[d]);
 s.style.setProperty('--c','var(--'+COL[d]+')');if(d==='queued')s.className='lq';lg.appendChild(s)}

// tree
const W=172,H=54,GX=18,GY=46,P=16;
const svg=$('tree');const byId={};S.nodes.forEach(n=>byId[n.id]=n);
let maxX=0,maxD=0;S.nodes.forEach(n=>{maxX=Math.max(maxX,n.x);maxD=Math.max(maxD,n.depth)});
const VW=P*2+(maxX+1)*W+maxX*GX, VH=P*2+(maxD+1)*H+maxD*GY;
const px=n=>P+n.x*(W+GX), py=n=>P+n.depth*(H+GY);
let vb={x:0,y:0,w:VW,h:VH};
function setVB(){svg.setAttribute('viewBox',vb.x+' '+vb.y+' '+vb.w+' '+vb.h)}
setVB();svg.style.maxWidth=Math.max(VW*1.1,320)+'px';
const ge=sv('g'),gn=sv('g');svg.appendChild(ge);svg.appendChild(gn);
for(const e of S.edges){const a=byId[e.from],b=byId[e.to];if(!a||!b)continue;
 const x1=px(a)+W/2,y1=py(a)+H,x2=px(b)+W/2,y2=py(b),my=(y1+y2)/2;
 ge.appendChild(sv('path',{d:`M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}`,class:'edge'+(b.ghost?' ghost':'')}))}
const nodeEls={};
for(const n of S.nodes){
 const g=sv('g',{class:'node d-'+n.decision,transform:`translate(${px(n)},${py(n)})`,tabindex:'0',role:'button',
  'aria-label':n.id+': '+n.title});
 g.appendChild(sv('title',{},n.id+' — '+n.title+' ('+n.decision+')'));
 g.appendChild(sv('rect',{width:W,height:H,rx:8}));
 g.appendChild(sv('text',{x:10,y:17,class:'nid'},cut(n.id,26)));
 g.appendChild(sv('text',{x:10,y:33},cut(n.title,27)));
 if(n.headline)g.appendChild(sv('text',{x:10,y:47,class:'badge'},cut(n.headline,30)));
 else if(n.ghost)g.appendChild(sv('text',{x:10,y:47,class:'badge'},'queued idea'));
 g.addEventListener('click',()=>select(n.id,true));
 g.addEventListener('keydown',ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();select(n.id)}});
 gn.appendChild(g);nodeEls[n.id]=g}

// pan (mouse drag) and zoom (buttons)
let drag=null;
svg.addEventListener('pointerdown',ev=>{if(ev.pointerType!=='mouse'||ev.target.closest('.node'))return;
 drag={x:ev.clientX,y:ev.clientY,vx:vb.x,vy:vb.y};svg.classList.add('drag');svg.setPointerCapture(ev.pointerId)});
svg.addEventListener('pointermove',ev=>{if(!drag)return;const r=vb.w/svg.getBoundingClientRect().width;
 vb.x=drag.vx-(ev.clientX-drag.x)*r;vb.y=drag.vy-(ev.clientY-drag.y)*r;setVB()});
svg.addEventListener('pointerup',()=>{drag=null;svg.classList.remove('drag')});
function zoom(f){const cx=vb.x+vb.w/2,cy=vb.y+vb.h/2;vb.w*=f;vb.h*=f;vb.x=cx-vb.w/2;vb.y=cy-vb.h/2;setVB()}
$('zin').onclick=()=>zoom(0.8);$('zout').onclick=()=>zoom(1.25);
$('zreset').onclick=()=>{vb={x:0,y:0,w:VW,h:VH};setVB()};

// side panel
function sec(title,text){if(text==null||text==='')return null;const d=el('div',{class:'sec'});
 d.appendChild(el('h3',{},title));d.appendChild(el('p',{},String(text)));return d}
function fmt(v){if(Array.isArray(v))return '['+v.map(fmt).join(', ')+']';
 if(typeof v==='number')return Number.isInteger(v)?String(v):String(+v.toPrecision(4));
 if(v&&typeof v==='object')return JSON.stringify(v);return v==null?'':String(v)}
function select(id,scroll){
 const n=byId[id];if(!n)return;
 Object.values(nodeEls).forEach(g=>g.classList.remove('sel'));nodeEls[id].classList.add('sel');
 if(location.hash.slice(1)!==id)history.replaceState(null,'','#'+encodeURIComponent(id));
 const p=$('pbody');p.textContent='';
 const top=el('div');const pill=el('span',{class:'pill'},LABEL[n.decision]||n.decision);colorVars(pill,n.decision);
 top.appendChild(el('span',{class:'muted'},n.id+'  '));top.appendChild(pill);p.appendChild(top);
 p.appendChild(el('div',{class:'pt'},n.title));
 const kv=el('dl',{class:'kv'});
 const rows=[['parent',n.parent],['created',n.created],['origin',n.origin],['operator',n.operator],
  ['branch',n.branch],['commit',n.commit],['agent doc',n.agent_doc_path],['note',n.note_path]];
 for(const k in (n.extra||{}))rows.push([k,fmt(n.extra[k])]);
 for(const [k,v] of rows){if(v==null||v==='')continue;kv.appendChild(el('dt',{},k));
  const dd=el('dd');if(k==='agent doc'||k==='note'||k==='branch'||k==='commit')dd.appendChild(el('code',{},v));
  else dd.textContent=v;kv.appendChild(dd)}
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
 if(n.note_html){const d=el('div',{class:'note'});d.innerHTML=n.note_html;p.appendChild(d)}
 if(scroll&&window.innerWidth<1000)$('panel').scrollIntoView({behavior:'smooth'})}

// timeline and daily summary
const ol=$('log');
if(!S.log.length)ol.appendChild(el('li',{class:'muted'},'No events logged.'));
for(const e of S.log){const li=el('li');li.appendChild(el('time',{datetime:e.time},e.time.replace('T',' ')));
 li.appendChild(el('span',{class:'who'},e.who+': '));li.appendChild(document.createTextNode(e.text));ol.appendChild(li)}
if(S.daily){$('dname').textContent=S.daily.name;$('daily').innerHTML=S.daily.html}
else $('daily').textContent='No daily summary yet.';

const want=decodeURIComponent(location.hash.slice(1));
select(byId[want]?want:(byId[cp.idea_id]?cp.idea_id:(real.length?real[real.length-1].id:S.nodes[0]&&S.nodes[0].id)));
})();
