from concurrent.futures import ThreadPoolExecutor
from common import *

def main():
    questions = [q for q in jread(RES/'funsd_manifest.json') if q['split']=='fit']
    by_page = defaultdict(list)
    for q in questions:
        by_page[q['page']].append(q)
    def on_page(item):
        page, qs = item
        im = img(page)
        scale = np.array([im.width, im.height]*2)
        labels = {}
        for q in qs:
            rect = bbox_crop(np.asarray(q['truth'])/scale, im.width, im.height)
            words, _, conf, elapsed = scan(im.crop(rect), 7, 3)
            txt = ' '.join(words)
            labels[q['id']] = dict(exact=plain(txt)==plain(q['answer']), confidence=np.mean(conf) if conf else 0., seconds=elapsed)
        return labels
    result = {}
    with ThreadPoolExecutor(3) as exe:
        for part in exe.map(on_page, by_page.items()):
            result.update(part)
    jwrite(RES/'fit_readability.json', result)
    print(len(result), sum(r['exact'] for r in result.values()), flush=True)

if __name__ == '__main__':
    main()
