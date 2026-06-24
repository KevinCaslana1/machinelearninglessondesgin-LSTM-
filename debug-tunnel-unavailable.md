# Debug Session: tunnel-unavailable

- Status: OPEN
- Symptom: 公网地址访问返回 `503 - Tunnel Unavailable` / `ERR_CONNECTION_CLOSED`
- Scope: `Streamlit` 本地服务与公网隧道转发链路
- Constraint: 在拿到运行时证据前，不修改业务逻辑

## Hypotheses

1. `cloudflared` 进程已经退出或被系统回收，导致 trycloudflare 地址失效。
2. `cloudflared` 仍在运行，但本地 `Streamlit` 服务没有稳定监听 `8501`，隧道回源失败。
3. `trycloudflare` 临时域名已被 Cloudflare 回收或连接被中间网络重置。
4. 备用公网隧道比 `cloudflared` 更稳定，当前需要切换分享地址而不是改前端代码。
5. 运行环境的代理 / 证书 / 防火墙只影响部分验证方式，但不影响浏览器真实访问。

## Evidence Log

- `streamlit run app.py --server.port 8501` 仍在运行，并输出 `Local URL: http://localhost:8501`
- `curl -I http://localhost:8501` 返回 `HTTP/1.1 200 OK`
- 旧 `cloudflared` 进程仍在运行，但用户侧访问 `fork-impose-operation-role.trycloudflare.com` 出现 `503 / ERR_CONNECTION_CLOSED`
- 结论：应用本体可用，故障位于临时公网隧道链路，而不是 `Streamlit` 页面代码
- 已停止旧 `cloudflared`，重新创建新临时隧道：`https://courage-minnesota-alarm-condo.trycloudflare.com`
- `curl -I https://courage-minnesota-alarm-condo.trycloudflare.com` 返回 `HTTP/1.1 200 OK`
- 备用 `localtunnel` 地址 `https://tough-times-jam.loca.lt` 也返回 `HTTP/1.1 200 OK`
- 推断：`trycloudflare` 在部分外部网络下可能被拦截或连接不稳定，`localtunnel` 可作为备用公网入口

## Next Step

- 请用户优先尝试 `localtunnel` 备用地址；若仍失败，再继续切换公网转发方案
