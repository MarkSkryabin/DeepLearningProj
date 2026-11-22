const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert');
const dir='C:/Users/skrya/.codex/visualizations/2026/11/17/01a1e8cf-50c7-7f52-ba16-c42b0e35e37b';
const a=fs.readFileSync(path.join(dir,'activations.html'),'utf8');
const elements={};
function el(id,value=''){return elements[id]={value,textContent:'',innerHTML:'',clientWidth:320,listeners:{},addEventListener(e,f){this.listeners[e]=f;}};}
el('dl-function','Sigmoid');el('dl-curve','both');
const json=a.match(/<script type="application\/json" data-viz-chart>([\s\S]*?)<\/script>/)[1];
let latest;
const root={querySelector(s){if(s==='[data-viz-chart]')return {textContent:json};if(s==='[data-viz-container]')return {};return elements[s.slice(1)];}};
const context={document:{getElementById:()=>root},window:{addEventListener(){}},mountChart:(c,conf)=>{latest={config:conf};return latest;}};
vm.createContext(context);
vm.runInContext(a.match(/<script type="module">([\s\S]*?)<\/script>/)[1].replace(/^import.*$/m,''),context);
const names=['Sigmoid','Tanh','ReLU','LeakyReLU','GELU'];
let configs=0;
for(const name of names)for(const mode of ['both','value','derivative']){
 elements['dl-function'].value=name;elements['dl-curve'].value=mode;elements['dl-function'].listeners.change();
 const c=latest.config;assert.equal(c.rows.length,241);assert(c.rows.flat().every(Number.isFinite));
 const atZero=c.rows[120];if(name==='Sigmoid'){assert.equal(atZero[1],0.5);assert.equal(atZero[2],0.25);}
 fs.writeFileSync(path.join(__dirname,'chart-state-'+configs+'.json'),JSON.stringify(c));configs++;
}
const b=fs.readFileSync(path.join(dir,'batchnorm-dropout.html'),'utf8');
for(const [id,v] of [['bn-mode','train'],['bn-shift','0'],['bn-gamma','1'],['bn-beta','0'],['drop-mode','train'],['drop-p','0.4']])el(id,v);
for(const id of ['bn-shift-out','bn-gamma-out','bn-beta-out','bn-dots','bn-detail','drop-p-out','drop-sample','drop-dots','drop-detail'])el(id);
const rootB={querySelector(s){assert(elements[s.slice(1)],s);return elements[s.slice(1)];},querySelectorAll(){return ['bn-mode','bn-shift','bn-gamma','bn-beta','drop-mode','drop-p'].map(id=>{const e=elements[id];e.tagName=id.endsWith('mode')?'SELECT':'INPUT';return e;});}};
const contextB={document:{getElementById:()=>rootB},window:{addEventListener(){}},ResizeObserver:class{observe(){}}};vm.createContext(contextB);vm.runInContext(b.match(/<script>([\s\S]*?)<\/script>/)[1],contextB);
assert(elements['bn-detail'].textContent.includes('среднее выхода 0'));
for(const mode of ['train','eval'])for(const s of [-3,0,3])for(const g of [-2,0,2])for(const beta of [-3,0,3]){
 elements['bn-mode'].value=mode;elements['bn-shift'].value=s;elements['bn-gamma'].value=g;elements['bn-beta'].value=beta;
 elements['bn-shift'].listeners.input();assert(!elements['bn-dots'].innerHTML.includes('NaN'));
 for(const m of elements['bn-dots'].innerHTML.matchAll(/(?:cx|x)="([\d.-]+)"/g))assert(+m[1]>=0&&+m[1]<=320);
}
elements['drop-mode'].value='eval';elements['drop-mode'].listeners.change();assert(elements['drop-detail'].textContent.includes('[3; 3; 3; 3; 3; 3; 3; 3]'));assert(elements['drop-sample'].disabled);
elements['drop-mode'].value='train';elements['drop-p'].value='0';elements['drop-p'].listeners.input();assert(elements['drop-detail'].textContent.includes('Нулей: 0'));
elements['drop-p'].value='0.8';elements['drop-p'].listeners.input();assert(!elements['drop-dots'].innerHTML.includes('NaN'));
console.log('PASS: '+configs+' activation configurations; 54 BatchNorm states; Dropout eval and probability endpoints.');
