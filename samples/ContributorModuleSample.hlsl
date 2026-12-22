// ContributorModuleSample.c's compute pass: writes value + index into a raw buffer, found by its bindless index.
cbuffer Constants : register(b0)
{
	uint outputDescriptorIndex;
	uint value;
	uint count;
};

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= count) return;
	RWByteAddressBuffer output = ResourceDescriptorHeap[outputDescriptorIndex];
	output.Store(id.x * 4, value + id.x);
}
