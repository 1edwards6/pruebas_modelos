const $ = (id) => document.getElementById(id);
let selectedFile = null;
let currentImageId = null;
let currentResult = null;
const modelColors = {v3:'#355fd6', v5:'#169b77', eh:'#a56bd7', clahe:'#e29b45', original:'#355fd6'};
const modelNames = {original:'Imagen original',v3:'V3 · Global',v5:'V5 · Gradiente',eh:'EH · Ecualización del histograma',clahe:'CLAHE · Adaptativo'};

function setStatus(element, message, kind='') { element.textContent = message; element.className = `status-message ${kind}`; }
function humanBytes(bytes) { if (bytes < 1024*1024) return `${(bytes/1024).toFixed(1)} KB`; return `${(bytes/1024/1024).toFixed(2)} MB`; }
function number(value, digits=3) { if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'; return Number(value).toLocaleString('es-CO',{maximumFractionDigits:digits}); }

const fileInput = $('fileInput');
$('chooseFileButton').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => { if (fileInput.files.length) setSelectedFile(fileInput.files[0]); });
function setSelectedFile(file) {
  selectedFile = file;
  $('fileName').textContent = `${file.name} · ${humanBytes(file.size)}`;
  $('inspectButton').disabled = false;
  $('originalSection').classList.add('hidden');
  $('comparisonSection').classList.add('hidden');
  currentImageId = null; currentResult = null;
  setStatus($('uploadStatus'), '');
}
const dropZone = $('dropZone');
['dragenter','dragover'].forEach(type => dropZone.addEventListener(type, e => { e.preventDefault(); dropZone.classList.add('dragover'); }));
['dragleave','drop'].forEach(type => dropZone.addEventListener(type, e => { e.preventDefault(); dropZone.classList.remove('dragover'); }));
dropZone.addEventListener('drop', e => { const f=e.dataTransfer.files?.[0]; if(f) setSelectedFile(f); });

$('inspectButton').addEventListener('click', async () => {
  if (!selectedFile) return;
  const button = $('inspectButton'); button.disabled = true; button.textContent = 'Inspeccionando…';
  setStatus($('uploadStatus'), 'Leyendo imagen y calculando sus características iniciales…');
  try {
    const form = new FormData(); form.append('file', selectedFile);
    const response = await fetch('/api/inspect', {method:'POST', body:form});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'No se pudo inspeccionar la imagen.');
    currentImageId = data.image_id;
    $('originalImage').src = data.preview_url;
    $('imageMeta').textContent = `${data.metadata.width.toLocaleString('es-CO')} × ${data.metadata.height.toLocaleString('es-CO')} px · ${data.metadata.format} · ${humanBytes(data.metadata.file_size_bytes)}`;
    window.originalHistogram = data.original_histogram;
    renderHistogram($('originalHistogram'), data.original_histogram, modelColors.original);
    renderMetricChips(data.original_metrics);
    $('originalSection').classList.remove('hidden');
    $('comparisonSection').classList.add('hidden');
    setStatus($('uploadStatus'), 'Imagen lista. Revisa el histograma y pulsa «Procesar los cuatro modelos».', 'success');
    $('originalSection').scrollIntoView({behavior:'smooth',block:'start'});
  } catch (error) { setStatus($('uploadStatus'), error.message, 'error'); }
  finally { button.disabled = false; button.innerHTML = 'Inspeccionar imagen <span>→</span>'; }
});

function renderMetricChips(metrics) {
  const preferred = ['Media','Desviación estándar','Entropía (bits)','Rango dinámico'];
  $('originalMetrics').innerHTML = preferred.map(key => `<div class="metric-chip"><span>${key}</span><strong>${number(metrics[key],3)}</strong></div>`).join('');
}

function collectParameters() {
  return {
    porcentaje_conservado:Number($('percentage').value), metodo:$('method').value,
    num_puntos:Number($('points').value), num_armonicos:Number($('harmonics').value),
    paso_busqueda:Number($('gridStep').value), banda_minima:Number($('band').value),
    region_minima:Number($('region').value), peso_exterior:Number($('weight').value),
    suavizado_gradiente:Number($('smooth').value), fusionar_celdas:$('merge').checked,
    umbral_desviacion:Number($('threshold').value), proteger_constantes:$('protect').checked,
    clahe_limite:Number($('claheLimit').value), clahe_grid:Number($('claheGrid').value)
  };
}

$('processButton').addEventListener('click', async () => {
  if (!currentImageId) return;
  const button=$('processButton'); button.disabled=true; button.textContent='Procesando los cuatro modelos…';
  setStatus($('processStatus'),'Ejecutando V3 global, V5 adaptativo, EH y CLAHE. El tiempo depende del tamaño de la imagen.');
  try {
    const response=await fetch(`/api/process/${currentImageId}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(collectParameters())});
    const data=await response.json();
    if(!response.ok) throw new Error(data.detail||'Error durante el procesamiento.');
    currentResult=data;
    renderResults(data);
    $('comparisonSection').classList.remove('hidden');
    setStatus($('processStatus'),'Procesamiento terminado correctamente.','success');
    $('comparisonSection').scrollIntoView({behavior:'smooth',block:'start'});
  } catch(error) { setStatus($('processStatus'),error.message,'error'); }
  finally { button.disabled=false; button.innerHTML='Procesar los cuatro modelos <span>→</span>'; }
});

function renderResults(data) {
  $('processingTime').textContent=`Tiempo total de procesamiento: ${number(data.duration_seconds,2)} s`;
  $('downloadBundle').href=data.exports.bundle_zip;
  $('downloadAll').href=data.exports.bundle_zip;
  $('downloadJson').href=data.exports.json;
  $('downloadMetrics').href=data.exports.metrics_csv;
  $('downloadHistograms').href=data.exports.histograms_csv;
  const variants=[['v3','V3','imageV3','downloadV3','histV3'],['v5','V5','imageV5','downloadV5','histV5'],['eh','EH','imageEH','downloadEH','histEH'],['clahe','CLAHE','imageCLAHE','downloadCLAHE','histCLAHE']];
  for(const [variant,label,imgId,linkId,histId] of variants) {
    const url=data.images[label];
    $(imgId).src=url;
    $(linkId).href=url; $(linkId).download=`resultado_${label.toLowerCase()}.png`;
    renderHistogram($(histId),data.histograms[label],modelColors[variant]);
  }
  renderMetricsTable(data.metrics);
  renderDiagnostics(data.v5_diagnostics);
}

function renderMetricsTable(metrics) {
  const keys=Object.keys(metrics.Original||{});
  const columns=['Original','V3','V5','EH','CLAHE'];
  $('metricsTable').querySelector('tbody').innerHTML=keys.map(key=>`<tr><td>${key}</td>${columns.map(model=>`<td>${number(metrics[model]?.[key],4)}</td>`).join('')}</tr>`).join('');
}
function renderDiagnostics(d) {
  const values=[
    ['Gradiente medio central',number(d.gradiente_medio_central,4)],
    ['Gradiente medio exterior',number(d.gradiente_medio_exterior,4)],
    ['Puntuación J',number(d.puntaje_J,4)],
    ['Grupos locales finales',d.grupos_locales_finales],
    ['Corte vertical',`${d.corte_vertical_px} px · ${number(d.corte_vertical_pct,2)}%`],
    ['Corte horizontal',`${d.corte_horizontal_px} px · ${number(d.corte_horizontal_pct,2)}%`],
    ['Fusión adaptativa',d.fusion_adaptativa?'Activada':'Desactivada'],
  ];
  $('diagnostics').innerHTML=values.map(([label,value])=>`<div class="diagnostic-tile"><span>${label}</span><strong>${value}</strong></div>`).join('');
}

function drawHistogram(canvas, counts, color, widthOverride) {
  const cssWidth=widthOverride||Math.max(280,canvas.clientWidth||600), cssHeight=Number(canvas.getAttribute('height'))||180;
  const scale=widthOverride?1:2, width=cssWidth*scale, height=cssHeight*scale;
  canvas.width=width; canvas.height=height; canvas.style.height=`${cssHeight}px`;
  const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,width,height);
  const left=42*scale,right=12*scale,top=12*scale,bottom=26*scale;
  const plotW=width-left-right,plotH=height-top-bottom;
  const total=counts.reduce((a,b)=>a+b,0)||1;
  const rel=counts.map(v=>v/total*100), max=Math.max(...rel,0.0001);
  ctx.font=`${10*scale}px DM Sans, sans-serif`; ctx.fillStyle='#8a94a5'; ctx.strokeStyle='#e9edf3'; ctx.lineWidth=1*scale;
  for(let i=0;i<=4;i++){const y=top+plotH*i/4;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(left+plotW,y);ctx.stroke();ctx.fillText(`${(max*(1-i/4)).toFixed(1)}%`,3*scale,y+3*scale);}
  const barW=plotW/256;
  ctx.fillStyle=color;
  for(let i=0;i<256;i++){const h=rel[i]/max*plotH;ctx.fillRect(left+i*barW,top+plotH-h,Math.max(1,barW+.2*scale),h);}
  ctx.fillStyle='#8a94a5';ctx.fillText('0',left-2*scale,height-7*scale);ctx.fillText('64',left+plotW*.25-6*scale,height-7*scale);ctx.fillText('128',left+plotW*.5-10*scale,height-7*scale);ctx.fillText('192',left+plotW*.75-9*scale,height-7*scale);ctx.fillText('255',left+plotW-18*scale,height-7*scale);
}
function renderHistogram(canvas,counts,color){drawHistogram(canvas,counts,color);}
function downloadHistogram(variant) {
  const info={v3:['histV3','V3'],v5:['histV5','V5'],eh:['histEH','EH'],clahe:['histCLAHE','CLAHE'],original:['originalHistogram','original']}[variant];
  const source=$(info[0]); const counts=currentResult?.histograms?.[info[1]] || window.originalHistogram;
  if(!counts) return;
  const off=document.createElement('canvas'); drawHistogram(off,counts,modelColors[variant]||modelColors.original,1400);
  off.toBlob(blob=>{const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=`histograma_${info[1].toLowerCase()}.png`;a.click();URL.revokeObjectURL(url);});
}
$('downloadOriginalHistogram').addEventListener('click',()=>downloadHistogram('original'));
document.querySelectorAll('.histogram-download').forEach(button=>button.addEventListener('click',()=>downloadHistogram(button.dataset.hist)));

const modal=$('imageModal');
document.querySelectorAll('[data-expand]').forEach(button=>button.addEventListener('click',()=>{
  const key=button.dataset.expand;
  const ids={original:'originalImage',v3:'imageV3',v5:'imageV5',eh:'imageEH',clahe:'imageCLAHE'};
  $('modalTitle').textContent=modelNames[key]; $('modalImage').src=$(ids[key]).src; modal.showModal();
}));
$('closeModal').addEventListener('click',()=>modal.close());
modal.addEventListener('click',e=>{if(e.target===modal)modal.close();});

for(const [id,out,format] of [['percentage','percentageValue',v=>`${v}%`],['points','pointsValue',v=>v],['harmonics','harmonicsValue',v=>v],['band','bandValue',v=>`${v}%`],['region','regionValue',v=>`${v}%`],['weight','weightValue',v=>Number(v).toFixed(2)],['smooth','smoothValue',v=>Number(v).toFixed(2)],['threshold','thresholdValue',v=>v],['claheLimit','claheLimitValue',v=>Number(v).toFixed(2)],['claheGrid','claheGridValue',v=>`${v} × ${v}`]]) {
  $(id).addEventListener('input',()=>$(out).textContent=format($(id).value));
}

