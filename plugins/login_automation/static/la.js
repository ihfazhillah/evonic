const A='/plugin/login-automation/api/targets';let cur=null;
const $=s=>document.querySelector(s);
const j=async(u,o={})=>{const r=await fetch(u,{credentials:'same-origin',headers:{'Content-Type':'application/json'},...o});const d=await r.json().catch(()=>({}));if(!r.ok&&r.status!==409)throw new Error(d.error||r.status);return d;};
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function load(){const d=await j(A);$('#obscuraStatus').textContent=`Lightpanda: ${d.lightpanda?'terpasang':'belum terpasang'} · Obscura: ${d.obscura?'terpasang':'belum terpasang'}`;
 $('#targetList').innerHTML=d.targets.map(t=>`<li data-id="${t.id}" class="${t.id===cur?'on':''}"><strong>${esc(t.name)}</strong><span class="la-muted">${esc(t.engine)}</span><span class="la-muted">${esc(t.username_masked)} / ${t.password_masked} · ${esc(t.last_status||'belum dijalankan')}</span></li>`).join('')||'<li class="la-muted">Belum ada target</li>';
 document.querySelectorAll('#targetList li[data-id]').forEach(li=>li.onclick=()=>select(+li.dataset.id));}
async function select(id){cur=id;const d=await j(`${A}/${id}`);const f=$('#form');
 for(const k of['engine','name','login_url','user_selector','pass_selector','submit_selector','success_url','success_check'])f[k].value=d.target[k]||'';
 f.username.value='';f.password.value='';f.username.placeholder=d.target.username_masked;f.password.placeholder=d.target.password_masked;
 $('#credHint').textContent='Kosongkan untuk tetap memakai kredensial tersimpan (terenkripsi).';
 $('#formTitle').textContent='Edit: '+d.target.name;$('#delBtn').hidden=false;$('#runCard').hidden=false;$('#scriptLink').href=`${A}/${id}/script`;
 $('#runs').innerHTML=d.runs.map(r=>`<li><strong>#${r.id} ${esc(r.status)}</strong><span class="la-muted">${new Date(r.started_at*1000).toLocaleString()}</span><pre>${esc(r.output||'')}</pre></li>`).join('')||'<li class="la-muted">Belum ada run</li>';
 load();if(d.runs[0]?.status==='running')setTimeout(()=>select(id),2000);}
function reset(){cur=null;$('#form').reset();$('#formTitle').textContent='Target baru';$('#delBtn').hidden=true;$('#runCard').hidden=true;$('#credHint').textContent='Wajib diisi untuk target baru.';load();}
$('#form').onsubmit=async e=>{e.preventDefault();const b=Object.fromEntries(new FormData(e.target));
 try{if(cur){await j(`${A}/${cur}`,{method:'PUT',body:JSON.stringify(b)});select(cur);}else{const d=await j(A,{method:'POST',body:JSON.stringify(b)});select(d.id);}}catch(x){alert(x.message);}
 e.target.password.value='';};
$('#newBtn').onclick=reset;
$('#delBtn').onclick=async()=>{if(cur&&confirm('Hapus target dan sesinya?')){await j(`${A}/${cur}`,{method:'DELETE'});reset();}};
const run=force=>j(`${A}/${cur}/run`,{method:'POST',body:JSON.stringify({force})}).then(()=>select(cur)).catch(x=>alert(x.message));
$('#runBtn').onclick=()=>run(false);$('#forceBtn').onclick=()=>run(true);
$('#clearBtn').onclick=async()=>{await j(`${A}/${cur}/session`,{method:'DELETE'});alert('Sesi dihapus');};
load();
