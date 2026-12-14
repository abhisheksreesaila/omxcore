// Recompute the ratios from the measured medians. SF10 random ran only on CPU.
(() => {
  const byId = id => document.getElementById(id);
  const median = x => [...x.ms].sort((a,b) => a-b)[1];
  const detail = byId('perquery');
  const chart = byId('comparison');
  let version = 0;
  async function update() {
    const request = ++version;
    const mac = byId('machine').value === 'mac';
    const scale = byId('scale').value;
    const base = 'bench/2026-11-12-' + (mac ? 'm4-' : '') + 'night/';
    const files = scale === '1' ? ['sf1-all'] : ['sf10-tpch','sf10-random-cpu'];
    const paths = files.map(name => base + name + '.json');
    chart.textContent = 'Loading results…';
    byId('raw').replaceChildren();
    detail?.replaceChildren();
    try {
      const datasets = await Promise.all(paths.map(loadJSON));
      if(request !== version) return;
      const all = Object.entries(Object.assign({}, ...datasets));
      const groups = [['Random SQL', /\/r/], ['TPC-H', /\/Q/]];
      const engines = [['duckdb','DuckDB'],['cpu','omxcore CPU'],['gpu','omxcore cold GPU']];
      chart.innerHTML = groups.map(([label,pattern]) => {
        const rows = all.filter(([id])=>pattern.test(id)).map(([,d])=>d);
        const bars = engines.map(([engine,name]) => {
          if(rows.some(r=>!r[engine])) return '<small>Cold GPU · not measured</small>';
          const ratio = Math.exp(rows.reduce((sum,r)=>sum+Math.log(median(r.duckdb)/median(r[engine])),0)/rows.length);
          return '<div class="rowline"><span>'+name+'</span><b>'+ratio.toFixed(2)+'×</b></div>'+
            '<div class="track"><i class="'+engine+'" style="width:'+ratio/2.1*100+'%"></i></div>';
        }).join('');
        return '<div><h3>'+label+' · '+rows.length+'</h3>'+bars+'</div>';
      }).join('');
      byId('raw').innerHTML = (mac ? 'M4 · DuckDB 1.5.6' : '24 CPU cores · DuckDB 1.5.1') +
        paths.map((url,i)=>'<a href="'+url+'">'+files[i]+'.json ↗</a>').join('');
      if(!detail) return;
      for(const [label,pattern] of groups){
        const panel=document.createElement('details');
        panel.innerHTML='<summary>'+label+'</summary><table><thead><tr><th>SQL</th><th>DuckDB</th><th>CPU</th><th>GPU</th></tr></thead><tbody></tbody></table>';
        const body=panel.querySelector('tbody');
        for(const [id,r] of all.filter(([id])=>pattern.test(id))){
          const row=body.insertRow();
          row.innerHTML='<th><details><summary>'+id+'</summary><pre></pre></details></th>';
          row.querySelector('pre').textContent=r.sql;
          for(const [key] of engines)row.insertCell().textContent=r[key]?median(r[key]).toFixed(2):'—';
        }
        detail.append(panel);
      }
    }catch(e){
      if(request===version)chart.textContent='Could not read the recorded timings. Open the method and logs below for the tables.';
    }
  }
  byId('machine').onchange=byId('scale').onchange=update;
  update();
})();
