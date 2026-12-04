"use strict";
const gallery=document.getElementById("gallery");
const ja=document.documentElement.lang==="ja";
const japanese={
  "anime-fantasy":["ランタンを持つ旅人","幻想的な風景に重なる銀髪、リボン、重なり合う布地。"],
  "anime-city":["午後の商店街","普段着、動きのあるポーズ、細かな街並み。"],
  "anime-magic":["星読みの魔法使い","揺れる衣装、細い装飾、複雑な背景に重なる光の演出。"],
  "illustration":["雪降る街角","細い描線と装飾品、描き込まれた背景。"],
  "bicycle":["自転車の細い構造","細いスポークと前景・背景が重なる部分。"],
  "garden":["風に揺れる衣装","風になびく髪とスカート、細かな庭園の背景。"],
  "cat":["毛並みと遮蔽物","家具に重なる細かな毛並み。接している家具が残る場合があります。"],
  "garden-motion":["複雑なシルエット","同じ庭園動画の別のポーズ。"],
  "cat-motion":["重なり合う前景","猫の動画の別フレーム。物体が互いに重なっています。"],
  "florist":["髪・ガラス・布地","細かな髪、半透明の布、花屋の背景に重なるガラス。透明部分に背景が残る場合があります。"]
};
function element(tag,cls,txt){const e=document.createElement(tag);if(cls)e.className=cls;if(txt)e.textContent=txt;return e;}
for(const [i,c] of window.BEN3_CASES.entries()){
  const [title,description]=ja?(japanese[c.id]||[c.title,c.description]):[c.title,c.description];
  const source=ja?c.source.replace("AI-generated still · ChatGPT via ego","AI生成画像 · ChatGPT（ego）").replace(/Muse video · (\d+)s frame/,"Muse動画 · $1秒地点"):c.source;
  const article=element("article",c.height>c.width?"case portrait":"case");
  const cmp=element("div","comparison");cmp.style.setProperty("--ratio",c.width+"/"+c.height);
  for(const [kind,alt] of [["after","BEN3 transparent result"],["before","Original image"]]){
    const layer=element("div","image-layer "+kind),img=element("img");
    img.src="assets/"+c.id+"-"+kind+".webp";img.alt=title+": "+(ja?(kind==="after"?"BEN3の透過画像":"元画像"):alt);img.width=c.width;img.height=c.height;img.draggable=false;
    img.loading=i<2?"eager":"lazy";img.decoding="async";layer.append(img);cmp.append(layer);
  }
  const divider=element("div","divider");divider.setAttribute("aria-hidden","true");divider.append(element("span","handle","↔"));cmp.append(divider);
  cmp.append(element("span","tag left",ja?"元画像":"ORIGINAL"),element("span","tag right",ja?"背景除去後":"CUTOUT"));
  const slider=element("input");slider.type="range";slider.min="0";slider.max="100";slider.step="1";slider.value="50";slider.setAttribute("aria-label",title+(ja?"：元画像の表示割合":" comparison: original image percentage"));
  function update(){cmp.style.setProperty("--split",slider.value+"%");slider.setAttribute("aria-valuetext",ja?"元画像 "+slider.value+"%、背景除去後 "+(100-Number(slider.value))+"%":slider.value+"% original, "+(100-Number(slider.value))+"% cutout");}
  slider.addEventListener("input",update);update();cmp.append(slider);
  const h=element("h3",null,title),desc=element("p",null,description),meta=element("div","meta");
  meta.append(element("span",null,source+" · "+c.width+" × "+c.height),element("span",null,c.ms+" ms"));
  const link=element("a",null,ja?"透過WebPをダウンロード":"Download transparent WebP");link.href="assets/"+c.id+"-after.webp";link.download=c.id+"-cutout.webp";meta.append(link);
  article.append(cmp,h,desc,meta);gallery.append(article);
}
document.querySelectorAll("input[name=background]").forEach(r=>r.addEventListener("change",()=>{if(r.checked)gallery.dataset.bg=r.value;}));
