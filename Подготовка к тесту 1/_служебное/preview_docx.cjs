const fs=require('fs'),path=require('path');
const {chromium}=require('playwright');
(async()=>{
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'});
const page=await browser.newPage({viewport:{width:1000,height:1400}});
await page.setContent('<div id="document"></div>');
await page.addScriptTag({path:require.resolve('jszip/dist/jszip.min.js')});
await page.addScriptTag({path:path.join(__dirname,'docx-preview.min.js')});
const bytes=fs.readFileSync(path.join(__dirname,'../Конспект к тесту.docx')).toString('base64');
await page.evaluate(async b=>{
const data=Uint8Array.from(atob(b),c=>c.charCodeAt(0));
await docx.renderAsync(data,document.getElementById('document'),null,{inWrapper:false,ignoreHeight:true,breakPages:false,renderHeaders:false,renderFooters:false});
},bytes);
await page.evaluate(()=>{
document.querySelectorAll('p').forEach(p=>{
if(/heading|title/i.test(p.className))p.style.breakAfter='avoid';
});
document.querySelectorAll('table').forEach(t=>{if(t.rows.length<5)t.style.breakInside='avoid';});
});
await page.addStyleTag({content:'@page{size:A4;margin:18mm 19mm} html,body{margin:0!important;padding:0!important;background:white!important} section.docx{width:auto!important;min-height:0!important;padding:0!important;box-shadow:none!important} article{margin:0!important} tr{break-inside:avoid} h1,h2,h3{break-after:avoid} p{orphans:2;widows:2} math{font-family:"Cambria Math"}'});
const stats=await page.evaluate(()=>({equations:document.querySelectorAll('math').length,text:document.body.innerText.length,scroll:document.body.scrollWidth,width:window.innerWidth}));
console.log(JSON.stringify(stats));
fs.writeFileSync(path.join(__dirname,'preview-stats.json'),JSON.stringify(stats));
await page.pdf({path:path.join(__dirname,'docx-browser-preview.pdf'),format:'A4',printBackground:true,preferCSSPageSize:true});
await browser.close();
})();
