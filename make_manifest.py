import json
import sys
import zipfile


def select(z):
    out = []
    for part, n in [("train", 25), ("test", 7)]:
        ids = z.read("vis-data/" + part + ".txt").decode().splitlines()
        for m in ["metal", "wood", "cloth"]:
            pool = []
            for f in ids:
                rows = z.read("vis-data/" + f + "_times.txt").decode().splitlines()
                ts = [float(l.split()[0]) for l in rows if l.split()[1:3] == [m, "hit"]]
                if len(ts) >= 4:
                    pool.append((len(ts), f, ts))
            used = {r["id"] for r in out}
            for _, f, ts in sorted((p for p in pool if p[1] not in used), reverse=True)[
                :n
            ]:
                info = z.getinfo("vis-data/" + f + "_denoised.wav")
                out.append(
                    {
                        "id": f,
                        "label": m,
                        "split": part,
                        "times": ts,
                        "offset": info.header_offset,
                        "size": info.compress_size,
                        "crc": info.CRC,
                    }
                )
    return out


if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as archive:
        records = select(archive)
    with open("manifest.json", "w") as file:
        json.dump(records, file, indent=1)
    print(len(records), sum(len(d["times"]) for d in records))
