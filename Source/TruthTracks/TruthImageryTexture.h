#pragma once
#include "CoreMinimal.h"
class UTexture2D;

// Photographic RGB only. Semantic masks retain their independent sampling.
UTexture2D* TruthImportImagery(TArrayView64<const uint8> Bytes,const TCHAR* Role);
