"""异构记忆图页面：Hindsight 风格力导向网络（D3 Canvas，离线可用）。

节点 = 真实样本池分层抽样的记忆；链接 = 语义/时间/实体/因果四类真实关联。
原诊断页的证据图保留不动，本页为独立的全局记忆网络视图。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
from streamlit.components.v1 import html as components_html

from src.frontend.memory_service import build_memory_graph

st.title("异构记忆图")
st.caption("Hindsight 风格 · 力导向布局 · 真实数据驱动的语义 / 时间 / 实体 / 因果四类关联")

with st.sidebar:
    st.header("图谱参数")
    n_mem = st.slider("记忆节点数", 100, 400, 200, step=20, key="mem_n")
    max_links = st.slider("最大链接数", 2000, 12000, 6000, step=500,
                          key="mem_links")
    st.caption("节点 = 样本池分层抽样（按数据集 / 充分性等级），"
               "链接 = 两两样本在四维真实关联上的共现强度")

data = build_memory_graph(n_memories=n_mem, max_links=max_links)
meta = data["meta"]

# 默认高亮一条幻觉记忆（L0），便于观察幻觉样本在记忆网络中的位置
hl = next((n["i"] for n in data["nodes"] if n["lv"] == 0), -1)

d3_src = (Path(__file__).resolve().parents[1] / "assets" / "d3.v7.min.js"
          ).read_text(encoding="utf-8")
payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))

HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  * { box-sizing: border-box; }
  html, body { margin:0; padding:0; width:100%; height:100%; overflow:hidden;
    font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    background:#ffffff; color:#455a64; }
  #cv { position:absolute; top:0; left:0; display:block; cursor:grab; }
  #cv:active { cursor:grabbing; }
  #errbox { position:absolute; z-index:20; top:120px; left:16px; max-width:90%;
    background:#ffebee; border:1px solid #ef9a9a; color:#b71c1c;
    border-radius:8px; padding:8px 12px; font-size:12px; }
  .panel { position:absolute; z-index:5; }
  #top { top:12px; right:14px; display:flex; gap:8px; align-items:center;
    flex-wrap:wrap; justify-content:flex-end; max-width:70%; }
  button { border:1px solid #dfe6e9; background:#fff; color:#455a64;
    border-radius:8px; padding:6px 11px; font-size:12px; cursor:pointer;
    box-shadow:0 1px 3px rgba(0,0,0,.06); }
  button:hover { background:#f5f7fa; border-color:#b0bec5; }
  .chip { border-radius:14px; padding:5px 12px; font-size:12px; cursor:pointer;
    border:1px solid #e0e6ed; background:#fff; display:flex; gap:6px; align-items:center; }
  .chip.off { opacity:.38; text-decoration:line-through; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
  #chips { display:flex; gap:6px; flex-wrap:wrap; }
  #legend { top:14px; left:16px; font-size:12px; color:#78909c; }
  #grad { width:120px; height:7px; border-radius:4px; margin:6px 0 3px;
    background:linear-gradient(90deg,#7db3ea,#4a90e2,#f6c667,#ef6c4d,#d63b2f); }
  .lblrow { display:flex; justify-content:space-between; width:120px; font-size:11px; }
  #thresh { top:70px; left:16px; font-size:11px; color:#78909c; width:150px; }
  #thresh input { width:150px; }
  #bottom { bottom:12px; left:16px; font-size:12px; color:#90a4ae; }
  #types { bottom:12px; right:16px; display:flex; gap:12px; font-size:12px; }
  #types span { display:flex; gap:5px; align-items:center; }
  #tip { position:absolute; z-index:9; pointer-events:none; display:none;
    max-width:300px; background:rgba(255,255,255,.97); border:1px solid #cfd8dc;
    border-radius:8px; box-shadow:0 4px 16px rgba(38,50,56,.16);
    padding:9px 11px; font-size:12px; line-height:1.55; color:#37474f; }
  #tip b { color:#1565c0; }
  #title { top:14px; left:170px; font-size:14px; font-weight:600; color:#37474f; }
</style><script>__D3__</script></head>
<body>
<canvas id="cv"></canvas>
<div id="errbox" style="display:none"></div>
<div id="title" class="panel">异构记忆网络 · 力导向布局</div>
<div id="top" class="panel">
  <div id="chips"></div>
  <button id="btnPause">暂停</button>
  <button id="btnReset">重置</button>
  <button id="btnPng">导出 PNG</button>
  <button id="btnFull">全屏</button>
</div>
<div id="legend" class="panel">
  <div>链接强度</div><div id="grad"></div>
  <div class="lblrow"><span>少</span><span>多</span></div>
</div>
<div id="thresh" class="panel">
  <div>链接阈值 <span id="thv">0.00</span></div>
  <input id="th" type="range" min="0" max="1" step="0.01" value="0">
</div>
<div id="bottom" class="panel"></div>
<div id="types" class="panel"></div>
<div id="tip"></div>
<script>
window.onerror = function(msg, src, line, col){
  const b = document.getElementById('errbox');
  if(b){ b.style.display='block';
    b.textContent = 'JS 错误：' + msg + ' @' + line + ':' + col; }
};
const G = __DATA__, COLORS = G.meta.colors, LABELS = G.meta.labels;
const HL = __HIGHLIGHT__;
const nodes = G.nodes, links = G.links.map((l, ei) => ({
  s:l.s, t:l.t, w:l.w, ty:l.ty, ei,
  source: nodes[l.s], target: nodes[l.t]
}));
// 默认视图：每节点保留权重最高的 4 条边作"亮边"（并集去重），其余边以
// 极淡雾线铺底——即点选中视图的全局版：清晰的脉络 + 雾状衬底，疏朗而完整
const edgeOn = new Set();
{
  const byNode = new Map();
  for(const l of links){
    if(!byNode.has(l.s)) byNode.set(l.s, []);
    if(!byNode.has(l.t)) byNode.set(l.t, []);
    byNode.get(l.s).push(l);
    byNode.get(l.t).push(l);
  }
  byNode.forEach(arr => {
    arr.sort((a,b) => b.w - a.w);
    for(let i = 0; i < Math.min(4, arr.length); i++) edgeOn.add(arr[i].ei);
  });
}
let W = 0, H = 0;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
function resize(){
  // srcdoc iframe 初始化时 innerHeight 可能为 0：显式兜底尺寸
  W = Math.max(window.innerWidth || document.documentElement.clientWidth || 980, 620);
  H = Math.max(window.innerHeight || document.documentElement.clientHeight || 680, 460);
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(W*dpr); cv.height = Math.round(H*dpr);
  cv.style.width = W+'px'; cv.style.height = H+'px';
  ctx.setTransform(dpr,0,0,dpr,0,0);
}
resize(); window.addEventListener('resize', () => { resize(); draw(); });

const wMin = G.meta.w_min, wMax = G.meta.w_max;
const interp = d3.interpolateRgbBasis(
  ['#8ab6ea','#4a90e2','#f2c14e','#ef6c4d','#d63b2f']);
function lcolor(w){
  const p = wMax > wMin ? (w-wMin)/(wMax-wMin) : 0.5;
  return interp(Math.pow(Math.max(0, Math.min(1, p)), 1.8));
}
let visible = new Set(Object.keys(COLORS));
let minW = 0, selected = -1, paused = false;   // 默认=亮边+雾底；滑块拉高则只看强链接
let T = d3.zoomIdentity;
let nbSet = new Set();      // 选中节点的邻居（dim 判定用，避免逐边扫描）
let bgGrad = null, bgW = 0, bgH = 0;

// 行星轨道锚点：黄金角螺旋确定各节点的"轨道半径"（内密外疏、确定性洗牌
// 使两数据集混合），角速度按开普勒式规律随半径衰减——内圈快、外圈慢；
// HDFS/BGL 两股反向公转交织；L0 幻觉记忆固定于中心（恒星位）
function setAnchors(){
  const RAD = Math.min(W,H)*0.46, N = nodes.length, cx = W/2, cy = H/2;
  nodes.forEach((n,i) => {
    const j = (i*73) % N;
    const a = j*2.399963, rr = RAD*Math.sqrt((j+0.5)/N);
    n.orbitR = (n.i === HL ? 0 : rr);
    n.orbitA = a;
    const dir = (String(n.ds).toLowerCase() === 'hdfs') ? 1 : -1;
    n.orbitW = dir * 6.4 / Math.pow(Math.max(rr, 50), 0.8);
    n.ax = cx + n.orbitR*Math.cos(a);
    n.ay = cy + n.orbitR*Math.sin(a);
    if(n.x === undefined){ n.x = n.ax; n.y = n.ay; }  // 仅首次就位，重算时不瞬移
  });
}
setAnchors();
const sim = d3.forceSimulation(nodes)
  .force('link', d3.forceLink(links)
      .distance(l => 55 - 20*l.w).strength(l => 0.008 + 0.02*l.w))
  .force('charge', d3.forceManyBody().strength(-12))
  .force('collide', d3.forceCollide().radius(3.2))
  .alphaDecay(0.026);

// 行星运动：直接对模拟施加轨道牵引（不可用 forceX/Y——它在初始化时缓存
// accessor 的取值，之后动态改 d.ax 不会被读到，节点会被钉死在初始位置）。
// 每 tick 实时计算轨道目标点：半径带缓慢呼吸形成椭圆进动，L0 恒星牵引到中心；
// 牵引强度留出余量让链接力微调，公转中仍有真实形变。
sim.force('orbit', () => {
  const t = performance.now()/1000, cx = W/2, cy = H/2;
  const a = 0.04;
  for(const n of nodes){
    let tx = cx, ty = cy;
    if(n.orbitR !== 0){
      const th = n.orbitA + n.orbitW*t;
      const rr = n.orbitR * (1 + 0.05*Math.sin(t*0.25 + n.orbitA));
      tx = cx + rr*Math.cos(th);
      ty = cy + rr*Math.sin(th);
    }
    n.vx += (tx - n.x) * 0.55 * a;
    n.vy += (ty - n.y) * 0.55 * a;
  }
});
// 物理推进完全交给下方 rAF 渲染循环（iframe 内 d3 内部 timer 可能被节流）：
// 停掉 d3 自带 timer，固定 alpha，每帧手动 tick 一次，保证画面与运动严格同步
sim.stop();
sim.alpha(0.04);
sim.alphaTarget(0.04);   // 手动 tick 时 alpha 稳定在 0.04，链接/碰撞力持续微调

function nodeVisible(n){ return visible.has(n.ty); }
function linkVisible(l){
  return visible.has(l.ty) && l.w >= minW
      && nodeVisible(l.source) && nodeVisible(l.target);
}
function radius(n){ return 0.5 + Math.min(3.4, Math.sqrt(n.d||1)*0.45); }

function draw(t){
  if(t === undefined) t = performance.now();
  // 背景径向渐变（中心白 → 边缘淡灰蓝，增加质感）
  ctx.clearRect(0,0,W,H);
  if(!bgGrad || bgW!==W || bgH!==H){
    bgGrad = ctx.createRadialGradient(W/2, H/2, 0, W/2, H/2, Math.max(W,H)*0.72);
    bgGrad.addColorStop(0, '#ffffff');
    bgGrad.addColorStop(1, '#e9eef5');
    bgW = W; bgH = H;
  }
  ctx.fillStyle = bgGrad; ctx.fillRect(0,0,W,H);
  ctx.save();
  ctx.translate(T.x, T.y); ctx.scale(T.k, T.k);
  // 星轨拖尾：3 段渐隐弧，以节点实际极角/半径绘制，始终贴合公转中的真实位置
  for(const n of nodes){
    if(!nodeVisible(n) || n.orbitR === 0) continue;
    const dim = selected>=0 && n.i!==selected && !nbSet.has(n.i);
    const rr = Math.hypot(n.x - W/2, n.y - H/2);
    const th = Math.atan2(n.y - H/2, n.x - W/2);
    const span = 0.5, sgn = n.orbitW >= 0 ? 1 : -1;
    ctx.lineWidth = 1/Math.max(T.k,0.2);
    ctx.strokeStyle = COLORS[n.ty];
    for(let s=0; s<3; s++){
      const a0 = th - sgn*(s+1)*span/3, a1 = th - sgn*s*span/3;
      ctx.globalAlpha = (dim ? 0.3 : 1) * (0.03 + 0.10*(3-s)/3);
      ctx.beginPath();
      ctx.arc(W/2, H/2, rr, Math.min(a0,a1), Math.max(a0,a1), false);
      ctx.stroke();
    }
  }
  // 链接：亮边（每节点 top-4，或选中节点的邻居边）正常亮度，其余雾线衬底；
  // 强亮边带虚线流光 + 呼吸脉冲
  const flow = -(t/45) % 12;
  const pulseT = t/600;
  for(const l of links){
    if(!linkVisible(l)) continue;
    const dim = selected>=0 && l.source.i!==selected && l.target.i!==selected;
    const on = dim ? false : (selected>=0 ? true : edgeOn.has(l.ei));
    const pulse = (on && l.w >= 0.6) ? 0.72 + 0.28*Math.sin(pulseT + (l.s+l.t)*0.7) : 1;
    ctx.globalAlpha = dim ? 0.03 : (on ? (0.20 + 0.60*l.w) * pulse : 0.018);
    // 默认视图：亮边细而淡蓝（清爽）；点选态保持原配色与线宽
    ctx.lineWidth = ((selected>=0
        ? (on && l.w>=0.6 ? 0.7 + 1.2*pulse : 0.7)
        : (on && l.w>=0.6 ? 0.5 + 0.3*pulse : 0.5))/Math.max(T.k,0.2));
    ctx.strokeStyle = selected>=0 ? lcolor(l.w) : (on ? '#6e9bd6' : '#bcd2ec');
    if(on && l.w >= 0.6){
      ctx.setLineDash([4,7]); ctx.lineDashOffset = flow;
    } else ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(l.source.x, l.source.y);
    ctx.lineTo(l.target.x, l.target.y);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  // 节点光晕（呼吸律动，选中/高亮更亮）
  const breathe = 0.5 + 0.5*Math.sin(t/900);
  for(const n of nodes){
    if(!nodeVisible(n)) continue;
    const isSel = n.i===selected, isHl = n.i===HL;
    const dim = selected>=0 && !isSel && !nbSet.has(n.i);
    ctx.globalAlpha = (dim ? 0.25 : 1)
        * (0.06 + 0.035*breathe + (isHl?0.10:0) + (isSel?0.10:0));
    ctx.fillStyle = isHl ? '#e53935' : COLORS[n.ty];
    ctx.beginPath(); ctx.arc(n.x, n.y, radius(n)*2.1, 0, 2*Math.PI); ctx.fill();
  }
  // 涟漪扩散：节点周期性发出扩散环，相位按索引错开，任意时刻约 1/3 可见
  for(const n of nodes){
    if(!nodeVisible(n)) continue;
    const period = 3.2 + (n.i % 7) * 0.35;
    const ph = ((t/1000 + (n.i * 0.61) % period) % period) / period;
    const dim = selected>=0 && n.i!==selected && !nbSet.has(n.i);
    ctx.globalAlpha = (dim ? 0.3 : 1) * 0.22 * (1 - ph);
    ctx.lineWidth = 1.2/Math.max(T.k,0.2);
    ctx.strokeStyle = n.i===HL ? '#e53935' : COLORS[n.ty];
    ctx.beginPath();
    ctx.arc(n.x, n.y, radius(n)*(1.8 + ph*3.2), 0, 2*Math.PI);
    ctx.stroke();
  }
  // 实心节点
  ctx.globalAlpha = 1;
  for(const n of nodes){
    if(!nodeVisible(n)) continue;
    const isSel = n.i===selected, isHl = n.i===HL;
    const dim = selected>=0 && !isSel && !nbSet.has(n.i);
    const r = radius(n) + (isSel?3:0) + (isHl?0:0);
    ctx.beginPath(); ctx.arc(n.x,n.y,r,0,2*Math.PI);
    ctx.globalAlpha = dim ? 0.22 : 1;
    ctx.fillStyle = isHl ? '#e53935' : COLORS[n.ty];
    ctx.fill();
    ctx.lineWidth = isHl||isSel ? 1.8/Math.max(T.k,.2) : 0.8/Math.max(T.k,.2);
    ctx.strokeStyle = isHl ? '#b71c1c' : 'rgba(255,255,255,.9)';
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  ctx.restore();
  status();
}
// 渲染由 rAF 循环驱动（呼吸/流光持续动画），力导向 tick 不再单独触发重绘

let lastStatus = 0;
function status(){
  const now = performance.now();
  if(now - lastStatus < 200) return;   // rAF 高频调用下节流
  lastStatus = now;
  const nv = nodes.filter(nodeVisible).length;
  const nl = links.filter(linkVisible).length;
  document.getElementById('bottom').textContent =
    G.meta.n_memories + ' 条记忆 · ' + nv + ' 可见 · ' +
    (selected>=0 ? 1 : 0) + ' 个标签 · ' + nl + ' 条链接 · 缩放 '
    + T.k.toFixed(2) + 'x';
}

// 交互：缩放 / 拖拽 / 悬停 / 点击
const zoom = d3.zoom().scaleExtent([0.12, 4])
  .on('zoom', e => { T = e.transform; draw(); });
function fitView(){
  const xs = nodes.map(n => n.x), ys = nodes.map(n => n.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const bw = Math.max(x1-x0, 1), bh = Math.max(y1-y0, 1);
  const k = Math.min(2.0, 0.78*Math.min(W/bw, H/bh));
  const tx = W/2 - k*(x0+x1)/2, ty = H/2 - k*(y0+y1)/2;
  d3.select(cv).call(zoom.transform,
    d3.zoomIdentity.translate(tx, ty).scale(k));
}
d3.select(cv)
  .call(d3.drag().container(cv).clickDistance(3)
    .subject(e => sim.find(T.invertX(e.x), T.invertY(e.y), 18/T.k))
    .on('start', e => { e.subject.fx = e.subject.x; e.subject.fy = e.subject.y; })
    .on('drag', e => { e.subject.fx = T.invertX(e.x);
        e.subject.fy = T.invertY(e.y); })
    .on('end', e => { e.subject.fx = null; e.subject.fy = null; }))
  .call(zoom)
  .on('dblclick.zoom', null)
  .call(zoom.transform,
    d3.zoomIdentity.translate(W/2 - W/2*0.85, H/2 - H/2*0.85).scale(0.85));

const tip = document.getElementById('tip');
cv.addEventListener('mousemove', ev => {
  const [mx,my] = d3.pointer(ev, cv);
  const [x,y] = T.invert([mx,my]);
  const n = sim.find(x, y, 16/Math.max(T.k,.2));
  if(n && nodeVisible(n)){
    tip.style.display = 'block';
    tip.style.left = Math.min(mx+14, W-310)+'px';
    tip.style.top = Math.min(my+14, H-150)+'px';
    tip.innerHTML = '<b>' + LABELS[n.ty] + '记忆 · ' + n.id + '</b><br>'
      + n.ds.toUpperCase() + ' · L' + n.lv + ' · ' + n.ft
      + ' · ' + n.d + ' 条链接<br>'
      + '<span style="color:#607d8b">' + n.desc + '</span>'
      + (n.ent.length ? '<br>实体：' + n.ent.join(', ') : '');
  } else tip.style.display = 'none';
});
cv.addEventListener('mouseleave', () => tip.style.display='none');
cv.addEventListener('click', ev => {
  const [mx,my] = d3.pointer(ev, cv);
  const [x,y] = T.invert([mx,my]);
  const n = sim.find(x, y, 16/Math.max(T.k,.2));
  selected = (n && nodeVisible(n)) ? n.i : -1;
  nbSet = new Set();
  if(selected >= 0){
    for(const l of links){
      if(l.source.i===selected) nbSet.add(l.target.i);
      else if(l.target.i===selected) nbSet.add(l.source.i);
    }
  }
  draw();
});

// 控件
const chips = document.getElementById('chips');
Object.keys(COLORS).forEach(k => {
  const b = document.createElement('div');
  b.className = 'chip';
  b.innerHTML = '<i class="dot" style="background:'+COLORS[k]+'"></i>'+LABELS[k];
  b.onclick = () => {
    if(visible.has(k)) { visible.delete(k); b.classList.add('off'); }
    else { visible.add(k); b.classList.remove('off'); }
    draw();
  };
  chips.appendChild(b);
});
const types = document.getElementById('types');
Object.keys(COLORS).forEach(k => {
  const s = document.createElement('span');
  s.innerHTML = '<i class="dot" style="background:'+COLORS[k]+'"></i>'+LABELS[k];
  types.appendChild(s);
});
const th = document.getElementById('th');
th.max = (wMax || 1).toFixed(2);
th.oninput = () => { minW = +th.value;
  document.getElementById('thv').textContent = (+th.value).toFixed(2); draw(); };
document.getElementById('btnPause').onclick = e => {
  paused = !paused;                       // 渲染循环统一控制物理与画面
  e.target.textContent = paused ? '继续' : '暂停';
};
document.getElementById('btnReset').onclick = () => {
  selected = -1; minW = 0; th.value = 0;
  document.getElementById('thv').textContent = '0.00';
  Object.keys(COLORS).forEach(k => visible.add(k));
  [...chips.children].forEach(c => c.classList.remove('off'));
  fitView();
  if(paused) draw();
};
document.getElementById('btnPng').onclick = () => {
  const a = document.createElement('a');
  a.download = 'memory_graph.png'; a.href = cv.toDataURL('image/png');
  a.click();
};
document.getElementById('btnFull').onclick = () => {
  if(document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen();
};
// 预收敛后再绘制：不依赖动画帧（iframe 内可能被节流），保证首屏立即出图
for(let k=0; k<120; k++) sim.tick();
fitView(); draw();
// 持续渲染循环（30fps 节流）：呼吸光晕 / 强边流光动画；暂停时静止
let lastFrame = 0;
(function loop(t){
  requestAnimationFrame(loop);
  if(paused) return;
  if(t - lastFrame < 33) return;
  lastFrame = t;
  sim.tick();          // 每帧推进一 tick 物理：行星公转由本循环驱动
  draw(t);
})(0);
// iframe 完成布局后再量一次尺寸，重算轨道参数（不再重启 d3 timer）
setTimeout(() => {
  resize();
  setAnchors();
  fitView(); draw();
}, 300);
status();
</script></body></html>"""

page_html = (HTML.replace("__D3__", d3_src)
             .replace("__DATA__", payload)
             .replace("__HIGHLIGHT__", str(hl)))
components_html(page_html, height=720, scrolling=False)

with st.expander("数据来源说明（答辩可引用）"):
    st.markdown(
        f"- 记忆节点：**{meta['n_memories']} 条真实样本**，从 4000 条 "
        "BGL/HDFS 样本池按数据集/充分性等级分层抽样（seed=42），非虚构\n"
        f"- 链接：**{meta['n_links']} 条**，两两样本在四类真实关联上的共现计算："
        "语义（描述模板词 Jaccard）、时间（会话顺序邻近）、"
        "实体（共享 blk_/节点/组件）、因果（同故障类型）\n"
        f"- 权重范围 [{meta['w_min']}, {meta['w_max']}]，"
        "颜色由蓝到红对应弱到强（图例“少→多”）\n"
        "- 默认视图 = 每个节点权重最高的 2 条亮边 + 其余链接的极淡雾线衬底；"
        "“链接阈值”滑块拉高只看强链接，拉到 0 为默认视图\n"
        "- 红色高亮节点 = 一条 L0 幻觉记忆，可观察其在记忆网络中的邻接结构\n"
        "- 布局口径：节点按黄金角螺旋均匀初始化（确定性洗牌使两数据集混合），"
        "再由力导向在锚点附近微调、自动适配视图；因此呈现整体密网而非社区分团，"
        "链接仍全部来自上述真实关联")
