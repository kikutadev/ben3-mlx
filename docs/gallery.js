"use strict";
const gallery=document.getElementById("gallery");
function element(tag,cls,txt){const e=document.createElement(tag);if(cls)e.className=cls;if(txt)e.textContent=txt;return e;}
for(const [i,c] of window.BEN3_CASES.entries()){
  const article=element("article",c.height>c.width?"case portrait":"case");
  const cmp=element("div","comparison");cmp.style.setProperty("--ratio",c.width+"/"+c.height);
  for(const [kind,alt] of [["after","BEN3 transparent result"],["before","Original image"]]){
    const layer=element("div","image-layer "+kind),img=element("img");
    img.src="assets/"+c.id+"-"+kind+".webp";img.alt=c.title+": "+alt;img.width=c.width;img.height=c.height;img.draggable=false;
    img.loading=i<2?"eager":"lazy";img.decoding="async";layer.append(img);cmp.append(layer);
  }
  const divider=element("div","divider");divider.setAttribute("aria-hidden","true");divider.append(element("span","handle","↔"));cmp.append(divider);
  cmp.append(element("span","tag left","ORIGINAL"),element("span","tag right","CUTOUT"));
  const slider=element("input");slider.type="range";slider.min="0";slider.max="100";slider.step="1";slider.value="50";slider.setAttribute("aria-label",c.title+" comparison: original image percentage");
  function update(){cmp.style.setProperty("--split",slider.value+"%");slider.setAttribute("aria-valuetext",slider.value+"% original, "+(100-Number(slider.value))+"% cutout");}
  slider.addEventListener("input",update);update();cmp.append(slider);
  const h=element("h3",null,c.title),desc=element("p",null,c.description),meta=element("div","meta");
  meta.append(element("span",null,c.source+" · "+c.width+" × "+c.height),element("span",null,c.ms+" ms"));
  const link=element("a",null,"Download transparent WebP");link.href="assets/"+c.id+"-after.webp";link.download=c.id+"-cutout.webp";meta.append(link);
  article.append(cmp,h,desc,meta);gallery.append(article);
}
document.querySelectorAll("input[name=background]").forEach(r=>r.addEventListener("change",()=>{if(r.checked)gallery.dataset.bg=r.value;}));
