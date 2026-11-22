const fs=require('fs'),path=require('path');
const sharp=require('sharp');
const {mathjax}=require('mathjax-full/js/mathjax.js');
const {TeX}=require('mathjax-full/js/input/tex.js');
const {SVG}=require('mathjax-full/js/output/svg.js');
const {liteAdaptor}=require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler}=require('mathjax-full/js/handlers/html.js');
const {AllPackages}=require('mathjax-full/js/input/tex/AllPackages.js');
const adaptor=liteAdaptor();RegisterHTMLHandler(adaptor);
const doc=mathjax.document('',{InputJax:new TeX({packages:AllPackages}),OutputJax:new SVG({fontCache:'local'})});
(async()=>{
const equations=JSON.parse(fs.readFileSync(path.join(__dirname,'equations.json'),'utf8'));
for(let i=0;i<equations.length;i++){
const markup=adaptor.outerHTML(doc.convert(equations[i],{display:true}));
if(markup.includes('data-mjx-error'))throw new Error('Math error '+i);
let svg=markup.slice(markup.indexOf('<svg'),markup.indexOf('</svg>')+6);
if(!svg.includes('xmlns='))svg=svg.replace('<svg ','<svg xmlns="http://www.w3.org/2000/svg" ');
svg=svg.replace(/(width|height)="([0-9.]+)(ex|em)"/g,(_,attr,n)=>`${attr}="${parseFloat(n)*8.5}px"`).replace(/currentColor/g,'#000000');
await sharp(Buffer.from(svg),{density:400}).png().toFile(path.join(__dirname,'equation-'+i+'.png'));
}
console.log('Rendered '+equations.length+' equations.');
})();
