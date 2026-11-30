// bfrun: low-overhead native runner for the xArm6 action head with BF16 graph boundaries (all 58 jobs per request).
//
// Same work as the delivered BF16 Python runner, done natively (bit-identical actions):
//  - every graph-to-graph edge is a device buffer handed to the next job (no host copy),
//  - state_enc and action_in write straight into the first core's hidden input (offset bindings),
//  - per-step constants (tau, AdaLN tables, output modulation) live in device buffers uploaded once,
//  - jobs are submitted asynchronously with W in flight; the MLA executes them in submission order,
//  - the host only packs the VL input and the actions (FP32 -> BF16, ties to even), and does the Euler update.
//
// usage: bfrun <plan.txt> <data dir> <out dir> <warm> <samples> [window=2] [multi-input.f32 [post-VL features.f32]]
// plan.txt (written by plan.py): graph lines and port lines, see plan.py.
#include <simaai/gst-api.h>  // Modalix MLArt runtime API (the header LLiMa's native build uses)
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <ctime>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace {
[[noreturn]] void die(const std::string& s) { throw std::runtime_error(s); }
uint64_t now_ns() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return uint64_t(t.tv_sec) * 1000000000ull + t.tv_nsec; }

mla_handle_p ctx = nullptr;
struct Buf { int fd = -1; uint32_t id = 0; size_t len = 0; void* map = MAP_FAILED; };
std::vector<Buf> all_bufs;
Buf alloc(size_t n) {
  Buf b; b.len = n;
  if (mla_alloc_dmabuf(ctx, n, 0, &b.fd, &b.id, nullptr) || !b.id || b.fd < 0) die("dmabuf allocation refused");
  b.map = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0);
  if (b.map == MAP_FAILED) die("mmap refused");
  all_bufs.push_back(b);
  return b;
}
void sync(const Buf& b, uint64_t flags) {
  dma_buf_sync s{flags}; int rc;
  do { rc = ioctl(b.fd, DMA_BUF_IOCTL_SYNC, &s); } while (rc && errno == EINTR);
  if (rc) die("DMA-BUF sync refused");
}
mla_tensor T(const Buf& b, uint64_t off = 0, uint64_t len = 0) { return mla_tensor{b.id, 0, off, len ? len : b.len}; }

inline uint16_t bf16(float x) {  // finite FP32 -> BF16, ties to even (same formula as the Python runner)
  uint32_t u; std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float f32(uint16_t h) { uint32_t u = uint32_t(h) << 16; float x; std::memcpy(&x, &u, 4); return x; }
void pack(const float* src, uint16_t* dst, size_t n) {
  size_t i = 0;
#ifdef __aarch64__
  // NEON: same integer rounding as bf16(); non-finite inputs are refused (exponent all ones)
  const uint32x4_t one = vdupq_n_u32(1), bias = vdupq_n_u32(0x7fffu), expo = vdupq_n_u32(0x7f800000u);
  uint32x4_t bad = vdupq_n_u32(0);
  for (; i + 8 <= n; i += 8) {
    uint32x4_t a = vreinterpretq_u32_f32(vld1q_f32(src + i)), b = vreinterpretq_u32_f32(vld1q_f32(src + i + 4));
    bad = vorrq_u32(bad, vorrq_u32(vceqq_u32(vandq_u32(a, expo), expo), vceqq_u32(vandq_u32(b, expo), expo)));
    a = vaddq_u32(a, vaddq_u32(bias, vandq_u32(vshrq_n_u32(a, 16), one)));
    b = vaddq_u32(b, vaddq_u32(bias, vandq_u32(vshrq_n_u32(b, 16), one)));
    vst1q_u16(dst + i, vcombine_u16(vshrn_n_u32(a, 16), vshrn_n_u32(b, 16)));
  }
  if (vmaxvq_u32(bad)) die("non-finite host data");
#endif
  for (; i < n; ++i) { if (!std::isfinite(src[i])) die("non-finite host data"); dst[i] = bf16(src[i]); }
}

struct Graph {
  std::string name, elf; mla_model_p m{};
  std::vector<uint32_t> inlen, outlen; std::vector<Buf> in, out; std::vector<mla_tensor> outs;
};
std::vector<Graph> G;  // index order: vl_prep, state_enc, action_in, action_out, then per DiT group i: text, image, core
struct Ports { int core[8][6]; int text[8][2]; int image[8][2]; int ain[2]; int aout[2]; } P{};
std::vector<Graph> KVG;                          // optional merged K/V producers (replace the 16 text/image jobs)
int kvsrc[8][4][2];                              // core i, {tk,tv,ik,iv} -> (merged graph, output slot)

std::vector<float> load_f32(const std::string& f, size_t n) {
  std::ifstream s(f, std::ios::binary); std::vector<float> v(n);
  if (!s.read(reinterpret_cast<char*>(v.data()), n * 4) || s.peek() != EOF) die("bad data file " + f);
  return v;
}

struct JobRec { int g; uint64_t hw, span; };
struct Q { mla_job_h h; int g; };
std::deque<Q> q; std::vector<JobRec> recs; unsigned W = 2; uint64_t max_out = 0;
void reap() {
  auto j = q.front(); q.pop_front(); uint64_t hw = 0, span = 0;
  int rc = mla_wait(j.h, &hw, &span); if (rc) die("mla_wait failed rc=" + std::to_string(rc) + " on graph " + std::to_string(j.g));
  recs.push_back({j.g, hw, span});
}
void submit_g(Graph& gr, int g, const std::vector<mla_tensor>& ins, const std::vector<mla_tensor>& outs) {
  if (ins.size() != gr.inlen.size() || outs.size() != gr.outlen.size()) die("arity " + gr.name);
  for (size_t i = 0; i < ins.size(); ++i) if (ins[i].length != gr.inlen[i]) die("IFM length " + gr.name + " slot " + std::to_string(i));
  for (size_t i = 0; i < outs.size(); ++i) if (outs[i].length != gr.outlen[i]) die("OFM length " + gr.name + " slot " + std::to_string(i));
  while (q.size() >= W) reap();
  mla_job_h h{};
  int rc = mla_submit_async(gr.m, int(ins.size()), ins.data(), int(outs.size()), outs.data(), &h);
  if (rc || !h) die("submit refused rc=" + std::to_string(rc) + " on " + gr.name);
  q.push_back({h, g}); max_out = std::max<uint64_t>(max_out, q.size());
}
void submit(int g, const std::vector<mla_tensor>& ins, const std::vector<mla_tensor>& outs) { submit_g(G[g], g, ins, outs); }
void drain() { while (!q.empty()) reap(); }
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 6) die("usage: bfrun <plan.txt> <data dir> <out dir> <warm> <samples> [window]");
    std::string plan = argv[1], data = argv[2], outdir = argv[3];
    int warm = std::atoi(argv[4]), samples = std::atoi(argv[5]);
    if (argc > 6) W = unsigned(std::atoi(argv[6]));
    if (W < 1 || W > 16 || warm < 0 || samples < 1 || samples > 200) die("bad counts");
    for (const char* s : {"MLA_OPTIONS", "MLA_POLICIES", "MLA_SWIL", "MLA_OCM", "LD_PRELOAD"})
      if (const char* p = getenv(s); p && *p) die(std::string("runtime override set: ") + s);

    {  // plan
      std::ifstream f(plan); std::string line;
      while (std::getline(f, line)) {
        std::istringstream l(line); std::string k; l >> k;
        if (k == "G") {
          Graph g; size_t ni, no; l >> g.name >> g.elf >> ni; g.inlen.resize(ni); for (auto& x : g.inlen) l >> x;
          l >> no; g.outlen.resize(no); for (auto& x : g.outlen) l >> x; if (!l) die("bad G line: " + line); G.push_back(g);
        } else if (k == "KVG") {
          Graph g; size_t ni, no; l >> g.name >> g.elf >> ni; g.inlen.resize(ni); for (auto& x : g.inlen) l >> x;
          l >> no; g.outlen.resize(no); for (auto& x : g.outlen) l >> x; if (!l) die("bad KVG line: " + line); KVG.push_back(g);
        } else if (k == "kvsrc") {
          int i, gi, sl; std::string w; l >> i >> w >> gi >> sl; int wi = w == "tk" ? 0 : w == "tv" ? 1 : w == "ik" ? 2 : w == "iv" ? 3 : -1;
          if (!l || wi < 0 || i < 0 || i > 7) die("bad kvsrc line: " + line); kvsrc[i][wi][0] = gi; kvsrc[i][wi][1] = sl;
        } else if (k == "core") { int i; l >> i; for (auto& x : P.core[i]) l >> x; }
        else if (k == "text") { int i; l >> i; l >> P.text[i][0] >> P.text[i][1]; }
        else if (k == "image") { int i; l >> i; l >> P.image[i][0] >> P.image[i][1]; }
        else if (k == "action_in") { l >> P.ain[0] >> P.ain[1]; }
        else if (k == "action_out") { l >> P.aout[0] >> P.aout[1]; }
        else if (!k.empty() && k[0] != '#') die("bad plan line: " + line);
      }
      if (G.size() != 28) die("plan must list 28 graphs");
    }

    char pg[] = "bfrun", c[] = "--connect", kk[] = "kernel", N[] = "-N", Po[] = "-Poff", t[] = "-t", b[] = "-b=no", x[] = "-x", four[] = "4";
    char* av[]{pg, c, kk, N, Po, t, b, x, four, nullptr};
    ctx = mla_get_handle_argv(9, av); if (!ctx) die("no MLA kernel context");

    for (auto* grp : {&G, &KVG}) for (auto& g : *grp) {
      g.m = mla_load_model(ctx, g.elf.c_str()); if (!g.m) die("ELF load refused: " + g.elf);
      auto L = mla_get_ifm_ofm_len_vector(g.m);
      if (!L.reloc_len_array.empty()) die("relocation buffers not handled: " + g.name);
      if (L.ifm_len_array.size() != g.inlen.size() || L.ofm_len_array.size() != g.outlen.size()) die("ELF arity differs from plan: " + g.name);
      for (size_t i = 0; i < g.inlen.size(); ++i) if (uint32_t(L.ifm_len_array[i]) != g.inlen[i]) die("ELF IFM size differs from plan: " + g.name);
      for (size_t i = 0; i < g.outlen.size(); ++i) if (uint32_t(L.ofm_len_array[i]) != g.outlen[i]) die("ELF OFM size differs from plan: " + g.name);
      for (auto n : g.outlen) { g.out.push_back(alloc(n)); g.outs.push_back(T(g.out.back())); }
    }
    enum { VL = 0, ST = 1, AIN = 2, AOUT = 3 };
    auto text = [](int i) { return 4 + 3 * i; }; auto image = [](int i) { return 5 + 3 * i; }; auto core = [](int i) { return 6 + 3 * i; };
    const uint32_t HID = 41 * 1536 * 2, SF = 1536 * 2, TOK = 40 * 1536 * 2;
    if (G[core(0)].inlen[P.core[0][0]] != HID || G[ST].outlen[0] != SF || G[AIN].outlen[0] != TOK) die("join sizes");
    // host-written inputs
    Buf vl_in = alloc(G[VL].inlen[0]), st_in = alloc(G[ST].inlen[0]), act_in = alloc(G[AIN].inlen[P.ain[0]]);
    // first-core join: [state features | action tokens] written in place by state_enc and action_in
    Buf join = alloc(HID);
    // constants
    auto feat = load_f32(data + "/features.f32", 144 * 2048);
    std::vector<uint8_t> mask(144); { std::ifstream s(data + "/mask.u8", std::ios::binary); s.read(reinterpret_cast<char*>(mask.data()), 144); }
    auto state = load_f32(data + "/state.f32", 132), noise = load_f32(data + "/noise.f32", 40 * 132);
    auto tau = load_f32(data + "/tau.f32", 4 * 61440), outm = load_f32(data + "/out.f32", 4 * 3072), ada = load_f32(data + "/ada.f32", 4 * 8 * 12288);
    std::array<Buf, 4> btau, bout; std::array<std::array<Buf, 8>, 4> bada;
    auto upload = [&](const float* src, size_t n, size_t cap) { Buf b = alloc(cap); sync(b, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
      std::memset(b.map, 0, cap); pack(src, static_cast<uint16_t*>(b.map), n); sync(b, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE); return b; };
    for (int s = 0; s < 4; ++s) {
      btau[s] = upload(&tau[s * 61440], 61440, G[AIN].inlen[P.ain[1]]);
      bout[s] = upload(&outm[s * 3072], 3072, G[AOUT].inlen[P.aout[1]]);
      for (int i = 0; i < 8; ++i) bada[s][i] = upload(&ada[(s * 8 + i) * 12288], 12288, G[core(i)].inlen[P.core[i][1]]);
    }
    unsigned images = 0; for (auto m : mask) { if (m > 1) die("mask"); images += m; } if (images != 128) die("mask population");

    std::vector<float> cur(40 * 132), nxt(40 * 132), vel(40 * 144);
    std::vector<std::vector<uint64_t>> times, hosts; std::vector<uint64_t> hostt; std::vector<std::vector<JobRec>> jobs; std::vector<float> last;
    const float* inject = nullptr;     // post-VL features to write straight into the VL output buffer (VL job skipped)
    auto request = [&](const float* state_p, const float* noise_p, std::vector<uint64_t>& tt) {
      recs.clear(); hostt.clear();
      uint64_t t0 = now_ns(); tt.push_back(t0);
      if (inject) {
        auto& ob = G[VL].out[0];
        sync(ob, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE); pack(inject, static_cast<uint16_t*>(ob.map), 144 * 2048);
        sync(ob, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE); hostt.push_back(now_ns());
      } else {  // VL input: stable image-first reorder, FP32 -> BF16 directly into the mapped IFM
        sync(vl_in, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        auto* d = static_cast<uint16_t*>(vl_in.map); unsigned nx[2] = {128u, 0u};
        for (unsigned i = 0; i < 144; ++i) { unsigned tgt = nx[mask[i]]++; pack(&feat[2048 * i], d + 2048 * tgt, 2048); }
        sync(vl_in, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        hostt.push_back(now_ns());
        submit(VL, {T(vl_in)}, G[VL].outs);
      }
      if (KVG.empty()) {
        for (int i = 0; i < 8; ++i) { submit(text(i), {G[VL].outs[0]}, G[text(i)].outs); submit(image(i), {G[VL].outs[0]}, G[image(i)].outs); }
      } else {
        for (size_t k = 0; k < KVG.size(); ++k) submit_g(KVG[k], int(G.size() + k), {G[VL].outs[0]}, KVG[k].outs);
      }
      {
        sync(st_in, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE); std::memset(st_in.map, 0, st_in.len);
        pack(state_p, static_cast<uint16_t*>(st_in.map), 132); sync(st_in, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
      }
      submit(ST, {T(st_in)}, {T(join, 0, SF)});
      std::copy(noise_p, noise_p + 40 * 132, cur.begin());
      for (int s = 0; s < 4; ++s) {
        sync(act_in, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE); std::memset(act_in.map, 0, act_in.len);
        pack(cur.data(), static_cast<uint16_t*>(act_in.map), 40 * 132); sync(act_in, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        { std::vector<mla_tensor> ins(2); ins[P.ain[0]] = T(act_in); ins[P.ain[1]] = T(btau[s]); submit(AIN, ins, {T(join, SF, TOK)}); }
        for (int i = 0; i < 8; ++i) {
          std::vector<mla_tensor> ins(6);
          ins[P.core[i][0]] = i ? G[core(i - 1)].outs[0] : T(join);
          ins[P.core[i][1]] = T(bada[s][i]);
          if (KVG.empty()) {
            ins[P.core[i][2]] = G[text(i)].outs[P.text[i][0]]; ins[P.core[i][3]] = G[text(i)].outs[P.text[i][1]];
            ins[P.core[i][4]] = G[image(i)].outs[P.image[i][0]]; ins[P.core[i][5]] = G[image(i)].outs[P.image[i][1]];
          } else {
            for (int w = 0; w < 4; ++w) ins[P.core[i][2 + w]] = KVG[kvsrc[i][w][0]].outs[kvsrc[i][w][1]];
          }
          submit(core(i), ins, G[core(i)].outs);
        }
        { std::vector<mla_tensor> ins(2); ins[P.aout[0]] = G[core(7)].outs[0]; ins[P.aout[1]] = T(bout[s]); submit(AOUT, ins, G[AOUT].outs); }
        drain(); hostt.push_back(now_ns());
        auto& vb = G[AOUT].out[0];
        sync(vb, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        auto* v = static_cast<const uint16_t*>(vb.map);
        for (int row = 0; row < 40; ++row) for (int j = 0; j < 132; ++j) {
          float d = f32(v[row * 144 + j]) * 0.25f;  // FP32 Euler step, as the Python runner: acts + raw[:, :, :132] * 0.25
          nxt[row * 132 + j] = cur[row * 132 + j] + d;
        }
        sync(vb, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        std::swap(cur, nxt); tt.push_back(now_ns());
      }
      if (recs.size() + (inject ? 1u : 0u) != (KVG.empty() ? 58u : 42u + KVG.size())) die("job count");
    };
    for (int r = 0; r < warm + samples; ++r) {
      std::vector<uint64_t> tt; request(state.data(), noise.data(), tt);
      times.push_back(tt); hosts.push_back(hostt); jobs.push_back(recs); last = cur;
    }
    if (argc > 7) {  // extra inputs: K x (132 state + 40*132 noise) FP32, one request each, all actions saved
      std::ifstream f(argv[7], std::ios::binary | std::ios::ate); size_t bytes = f.tellg(); f.seekg(0);
      std::vector<float> feats; if (argc > 8) {
        std::ifstream ff(argv[8], std::ios::binary | std::ios::ate); size_t fb = ff.tellg(); ff.seekg(0);
        if (!fb || fb % (144 * 2048 * 4)) die("bad features file"); feats.resize(fb / 4); ff.read(reinterpret_cast<char*>(feats.data()), fb); }
      const size_t hdr = feats.empty() ? 0 : 1, per = (hdr + 132 + 40 * 132) * 4; if (!bytes || bytes % per) die("bad multi-input file");
      std::vector<float> mi(bytes / 4); f.read(reinterpret_cast<char*>(mi.data()), bytes);
      std::ofstream o(outdir + "/actions_multi.f32", std::ios::binary);
      for (size_t k = 0; k < bytes / per; ++k) {
        const float* e = &mi[k * (per / 4)];
        if (hdr) { size_t ob = size_t(e[0]); if ((ob + 1) * 144 * 2048 > feats.size()) die("observation index"); inject = &feats[ob * 144 * 2048]; }
        std::vector<uint64_t> tt; request(e + hdr, e + hdr + 132, tt);
        o.write(reinterpret_cast<const char*>(cur.data()), cur.size() * 4);
      }
      inject = nullptr;
      std::printf("BFRUN_MULTI %zu requests\n", bytes / per);
    }

    {  // results
      std::ofstream a(outdir + "/actions_last.f32", std::ios::binary); a.write(reinterpret_cast<const char*>(last.data()), last.size() * 4);
      std::ofstream j(outdir + "/bfrun.json");
      j << "{\"window\":" << W << ",\"max_outstanding\":" << max_out << ",\"warm\":" << warm << ",\"names\":[";
      for (size_t i = 0; i < G.size(); ++i) j << (i ? "," : "") << "\"" << G[i].name << "\"";
      for (auto& g : KVG) j << ",\"" << g.name << "\"";
      j << "],\"requests\":[";
      for (size_t r = 0; r < times.size(); ++r) {
        j << (r ? "," : "") << "{\"t_ns\":["; for (size_t i = 0; i < times[r].size(); ++i) j << (i ? "," : "") << times[r][i];
        j << "],\"host_ns\":["; for (size_t i = 0; i < hosts[r].size(); ++i) j << (i ? "," : "") << hosts[r][i];
        j << "],\"jobs\":["; for (size_t i = 0; i < jobs[r].size(); ++i) j << (i ? "," : "") << "[" << jobs[r][i].g << "," << jobs[r][i].hw << "," << jobs[r][i].span << "]";
        j << "]}";
      }
      j << "]}\n";
    }
    std::vector<double> full; for (size_t r = warm; r < times.size(); ++r) full.push_back((times[r].back() - times[r][0]) / 1e6);
    std::sort(full.begin(), full.end());
    double hw = 0; for (size_t r = warm; r < jobs.size(); ++r) for (auto& x : jobs[r]) hw += x.hw; hw /= double(jobs.size() - warm) * 1000.0;
    std::printf("BFRUN_COMPLETE window %u max_outstanding %lu full_ms p50 %.3f min %.3f max %.3f | tile_ms %.3f\n", W, (unsigned long)max_out,
                full[full.size() / 2], full.front(), full.back(), hw);
    for (auto& g : G) if (g.m) mla_free_model(g.m);
    for (auto& g : KVG) if (g.m) mla_free_model(g.m);
    for (auto& b : all_bufs) { munmap(b.map, b.len); mla_release_dmabuf(ctx, b.id); close(b.fd); }
    mla_free_handle(ctx);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "BFRUN_ERROR %s\n", e.what());
    return 1;
  }
}
