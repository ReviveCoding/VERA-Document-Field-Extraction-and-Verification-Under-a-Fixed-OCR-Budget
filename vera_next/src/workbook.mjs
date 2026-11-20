import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const [input, outputDir] = process.argv.slice(2);
const sheets = JSON.parse(await fs.readFile(input, "utf8"));
const wb = Workbook.create();
const letter = (i) => String.fromCharCode(65 + i);
for (const spec of sheets) {
  const sh = wb.worksheets.add(spec.name);
  const totalCols = Math.max(...spec.blocks.map((b) => b.headers.length));
  const last = letter(totalCols - 1);
  const rows = spec.blocks.reduce((s, b) => s + b.rows.length + 4, 5);
  sh.getRange("A1:" + last + rows).format.font = {name:"Malgun Gothic", size:10, color:"#20393D"};
  const title = sh.getRange("A1:" + last + "1");
  title.merge();
  sh.getRange("A1").values = [[spec.name]];
  title.format.fill = "#16434C";
  title.format.font = {name:"Malgun Gothic", size:17, bold:true, color:"#FFFFFF"};
  title.format.rowHeight = 33;
  const note = sh.getRange("A2:" + last + "2");
  note.merge();
  sh.getRange("A2").values = [[spec.subtitle]];
  note.format.font = {name:"Malgun Gothic", size:10, color:"#49656A"};
  note.format.rowHeight = 28;
  sh.freezePanes.freezeRows(5);
  const widths = new Array(totalCols).fill(14);
  let row = 4;
  for (const b of spec.blocks) {
    const end = letter(b.headers.length - 1);
    const section = sh.getRange("A" + row + ":" + end + row);
    section.merge();
    sh.getRange("A" + row).values = [[b.title]];
    section.format.fill = "#DCECEE";
    section.format.font = {name:"Malgun Gothic",size:11,bold:true,color:"#174F59"};
    section.format.rowHeight = 23;
    row++;
    const header = sh.getRange("A" + row + ":" + end + row);
    header.values = [b.headers];
    header.format.font = {name:"Malgun Gothic", size:10, bold:true, color:"#20535B"};
    header.format.fill = "#F0F6F6";
    header.format.rowHeight = 24;
    const start = ++row;
    const finish = start + b.rows.length - 1;
    const values = b.rows.map((line) => line.map((x, i) => (b.types[i] === "pp" && x != null) ? 100 * x : x));
    sh.getRange("A" + start + ":" + end + finish).values = values;
    for (const [i, type] of b.types.entries()) {
      const col = letter(i);
      const range = sh.getRange(col + start + ":" + col + finish);
      const formats = {pct:"0.0%", int:"#,##0", num:"0.000", one:"#,##0.0", pp:"0.00;[Red](0.00);0.00"};
      if (type === "formula_pp") {
        range.formulas = b.rows.map((_,j) => ["=100*(E"+(start+j)+"-D"+(start+j)+")/C"+(start+j)]);
        range.format.numberFormat = formats.pp;
      } else if (type.startsWith("ratio")) {
        const n = Number(type.slice(5));
        const denom = b.headers.indexOf("문항 수");
        range.formulas = b.rows.map((_,j) => ["="+letter(n-1)+(start+j)+"/"+letter(denom)+(start+j)]);
        range.format.numberFormat = "0.0%";
      } else if (type in formats) {
        range.format.numberFormat = formats[type];
      }
      const requested = type === "long" ? 44 : type === "text" ? 28 : Math.max(13, b.headers[i].length * 2.05 + 2);
      widths[i] = Math.max(widths[i], requested);
    }
    row = finish + 3;
  }
  widths.forEach((width,i) => {
    sh.getRange(letter(i) + "1:" + letter(i) + rows).format.columnWidth = width;
  });
  const sources = {
    "주요 비교":"원표  paired_contrasts.csv  ·  DocVQA 발췌본  https://huggingface.co/datasets/nielsr/docvqa_1200_examples",
    "문서 판독":"원표  deployment_cases.csv, format_cases.csv, decoder_costs.csv  ·  모델  https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct",
    "검색과 위치":"원표  retrieval_cases.csv, location_cases.csv  ·  외부 위치 주석  https://guillaumejaume.github.io/FUNSD/",
    "재판독과 승인":"원표  routing_cases.csv, risk_cases.csv, risk_agreement_cases.csv  ·  자료 분할  dataset_keys.jsonl",
    "양식 OCR":"원표  ocr_repair_cases.csv, field_cases.csv, ocr_replication_cases.csv  ·  원본 이미지  https://guillaumejaume.github.io/FUNSD/download/",
    "코드 검사":"원표  planner_cases.csv, code_cases.csv  ·  검사 입력  code_hidden.jsonl, challenge_holdout.jsonl"
  };
  const sourceLine = sh.getRange("A"+row+":"+last+row);
  sourceLine.merge();
  sh.getRange("A"+row).values = [[sources[spec.name]]];
  sourceLine.format.font = {name:"Malgun Gothic",size:9,color:"#526D70"};
  sourceLine.format.rowHeight = 25;
}
wb.recalculate();
const check = await wb.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:5},summary:"formula errors"});
if ((check.ndjson || "").includes('"cell":')) throw Error("Formula error in exported results");
const proof = await wb.inspect({kind:"table",range:"주요 비교!C6:F7",include:"values,formulas",tableMaxRows:2,tableMaxCols:4});
if (!proof.ndjson) throw Error("Missing primary result");
await fs.mkdir(outputDir,{recursive:true});
const file = await SpreadsheetFile.exportXlsx(wb);
await file.save(path.join(outputDir,"VERA_Followup_Comparison_Tables.xlsx"));
