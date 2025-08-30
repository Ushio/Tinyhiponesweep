#include <iostream>
#include <memory>
#include <string>
#include <sstream>
#include <vector>
#include <assert.h>

#include "Orochi/Orochi.h"
#include "tinyhiponesweep.h"

class DeviceStopwatch
{
public:
    DeviceStopwatch(oroStream stream)
    {
        m_stream = stream;
        oroEventCreateWithFlags(&m_start, oroEventDefault);
        oroEventCreateWithFlags(&m_stop, oroEventDefault);
    }
    ~DeviceStopwatch()
    {
        oroEventDestroy(m_start);
        oroEventDestroy(m_stop);
    }
    DeviceStopwatch(const DeviceStopwatch&) = delete;
    void operator=(const DeviceStopwatch&) = delete;

    void start() { oroEventRecord(m_start, m_stream); }
    void stop() { oroEventRecord(m_stop, m_stream); }

    float getElapsedMs() const
    {
        oroEventSynchronize(m_stop);
        float ms = 0;
        oroEventElapsedTime(&ms, m_start, m_stop);
        return ms;
    }
private:
    oroStream m_stream;
    oroEvent m_start;
    oroEvent m_stop;
};

struct splitmix64
{
    uint64_t x = 0; /* The state can be seeded with any value. */

    uint64_t next()
    {
        uint64_t z = (x += 0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }
};

template <class ValType>
void run(oroDevice device)
{
    tinyhiponesweep::OnesweepSort onesweep(device);

    splitmix64 rng;
    for (int j = 0; j < 10; j++)
    {
        int N = (1u << 23) + 3;
        std::vector<ValType> xs(N);
        std::vector<uint32_t> indices(N);
        for (int i = 0; i < N; i++)
        {
            xs[i] = rng.next();
            indices[i] = i;
        }

        ValType* xsBuffer;
        ValType* xsTmp;
        uint32_t* indicesBuffer;
        uint32_t* indicesTmp;
        oroMalloc((void**)&xsBuffer, sizeof(ValType) * xs.size());
        oroMalloc((void**)&xsTmp, sizeof(ValType) * xs.size());

        oroMalloc((void**)&indicesBuffer, sizeof(uint32_t) * xs.size());
        oroMalloc((void**)&indicesTmp, sizeof(uint32_t) * xs.size());

        oroMemcpyHtoD(xsBuffer, xs.data(), sizeof(ValType) * xs.size());
        oroMemcpyHtoD(indicesBuffer, indices.data(), sizeof(uint32_t) * xs.size());

        DeviceStopwatch sw(0);
        sw.start();
        onesweep.sort({ xsBuffer, indicesBuffer }, { xsTmp, indicesTmp }, N, 0, sizeof(ValType) * 8, 0);
        sw.stop();
        printf("%f ms\n", sw.getElapsedMs());

        std::vector<ValType> sortedXs(xs.size());
        std::vector<uint32_t> sortedIndices(xs.size());
        oroMemcpyDtoH(sortedXs.data(), xsBuffer, sizeof(ValType) * xs.size());
        oroMemcpyDtoH(sortedIndices.data(), indicesBuffer, sizeof(uint32_t) * xs.size());

        for (int i = 0; i < N - 1; i++)
        {
            assert(sortedXs[i] == xs[sortedIndices[i]]);
            assert(sortedXs[i] <= sortedXs[i + 1]);
        }

        oroFree(xsBuffer);
        oroFree(xsTmp);
        oroFree(indicesBuffer);
        oroFree(indicesTmp);
    }
}

int main() {
    if (oroInitialize((oroApi)(ORO_API_HIP | ORO_API_CUDA), 0))
    {
        printf("failed to init..\n");
        return 0;
    }

    int DEVICE_INDEX = 0;
    oroInit(0);
    oroDevice device;
    oroDeviceGet(&device, DEVICE_INDEX);
    oroCtx ctx;
    oroCtxCreate(&ctx, 0, device);
    oroCtxSetCurrent(ctx);

    oroDeviceProp props;
    oroGetDeviceProperties(&props, device);

    bool isNvidia = oroGetCurAPI(0) & ORO_API_CUDADRIVER;

    printf("Device: %s\n", props.name);
    printf("Cuda: %s\n", isNvidia ? "Yes" : "No");

    run<uint32_t>(device);
    run<uint64_t>(device);
}
