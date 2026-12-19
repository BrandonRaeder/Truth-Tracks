// Original MIT. Shape labels v1 (docs/SHAPE_LABELS_V1.md). Included INSIDE struct FTruthLabels (TruthLabels.cpp), so
// everything here is a member of the label pass and sees its components / classes.
//
// (1) Mesh shapes (always, with -TTLabels): WriteShapeMeshes() writes labels/shapes/meshes.bin + meshes.json: the triangle
//     mesh of every "pieces" component (one LOD, the finest with <= -TTShapeMaxTris triangles, default 6000) in component
//     local metres, plus the component's local box (the box pieces_*.csv poses were built from). tools/shape_labels_v1.py
//     places each mesh with the pieces poses: enu = center + sum_k axis_k * scale_k * (v_k - box_center_k),
//     scale_k = half_k / box_extent_k. Components whose class replaces the mesh box (box_cm: vertex-animated people) and
//     wildlife (pose boxes) keep boxes.
// (2) Radar line of sight (opt-in: -TTRadarGeometry=<json> or -TTRadarLook=<azimuth_deg>,<elevation_deg>): at every label
//     frame (every -TTRadarEvery=N), for every radar target (a native group of a vehicle / boat / aircraft class), three
//     orthographic SceneDepth captures looking along the radar line of sight at the target: target only (A), target +
//     water surfaces (W), full scene (F). amodal = A valid and W == A (above the water surface); modal = amodal and
//     F == A (nothing else in front along the radar ray). labels/radar_view/<frame>.json keeps, per target, the capture
//     frame (ENU origin, right, up, forward, pixel size), the crop and row-major run lengths of both masks, and
//     visible_fraction = modal / amodal. The radar is at the geometry file's position (linear interpolation in time; ENU
//     metres in the scene frame, may be thousands of km away) or infinitely far along the -TTRadarLook direction.
//     Volumetric clouds and translucent sprites write no depth, so they never block the radar.
//     -TTRadarViewPx=1024 (capture size), -TTRadarMinRes=0.1 (m/px floor), -TTRadarStandoff=2000 (m, capture distance:
//     occluders farther along the ray are not seen; the capture depth range ends at 2621 m),
//     -TTRadarClasses=car,van,... (default below).

struct FRadarSample {double T=0;FVector P=FVector::ZeroVector;};
TArray<FRadarSample> RadarSamples;FVector RadarLook=FVector::ZeroVector;bool bRadar=false;FString RadarSource;
TStrongObjectPtr<USceneCaptureComponent2D> RadarCap;TStrongObjectPtr<UTextureRenderTarget2D> RadarRT;
int32 RadarPx=1024,RadarEvery=1,RadarFrames=0;double RadarMinRes=.1,RadarStandoff=2000.,RadarMargin=3.;int64 RadarCaptures=0,RadarTargetFrames=0;
TArray<int32> WaterComps;TMap<FString,TArray<int32>> RadarGroups;TArray<FString> RadarClasses;FString RadarError;
int32 ShapeMeshes=0,ShapeComponents=0,ShapeMaxTris=6000;int64 ShapeTriangles=0,ShapeBytes=0;bool bShapesOk=false;

static bool SaveShapeJson(const TSharedPtr<FJsonObject>& O,const FString& Path) {
    FString Text;auto W=TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Text);
    if(!FJsonSerializer::Serialize(O.ToSharedRef(),W))return false;
    return FFileHelper::SaveStringToFile(Text,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
static TArray<TSharedPtr<FJsonValue>> Vec3Json(const FVector& V,double Scale=1.) {
    TArray<TSharedPtr<FJsonValue>> A;for(int32 K=0;K<3;++K)A.Add(MakeShared<FJsonValueNumber>(FMath::RoundToDouble(V[K]*Scale*1e6)/1e6));return A;
}

// Vertex-clustering decimation for single-LOD meshes over -TTShapeMaxTris (e.g. 3M-triangle vehicle bodies): vertices are
// merged per cubic cell (mean position), collapsed / duplicate triangles dropped; the cell grows until the cap is met, so
// the silhouette error is about one cell (cm for vehicles). Returns the cell size (m), 0 when it failed.
static double ShapeClusterDecimate(const TArray<float>& P,const TArray<uint32>& Idx,int32 MaxTris,TArray<float>& OutP,TArray<uint32>& OutIdx) {
    const int32 NV=P.Num()/3;if(NV==0)return 0;
    FVector3f Lo(P[0],P[1],P[2]),Hi=Lo;for(int32 V=1;V<NV;++V){const FVector3f X(P[V*3],P[V*3+1],P[V*3+2]);Lo=Lo.ComponentMin(X);Hi=Hi.ComponentMax(X);}
    const double Diag=FMath::Max(1e-4,double((Hi-Lo).Size()));double Cell=Diag/FMath::Sqrt(double(MaxTris))*.3;
    TArray<int32> Map;Map.SetNumUninitialized(NV);
    for(int32 Iter=0;Iter<40;++Iter,Cell*=1.25) {
        TMap<uint64,int32> Cells;TArray<double> Sum;TArray<int32> Cnt;
        for(int32 V=0;V<NV;++V) {
            const uint64 IX=uint64(FMath::Clamp(int64((P[V*3]-Lo.X)/Cell),int64(0),int64(0x1FFFFF))),IY=uint64(FMath::Clamp(int64((P[V*3+1]-Lo.Y)/Cell),int64(0),int64(0x1FFFFF))),IZ=uint64(FMath::Clamp(int64((P[V*3+2]-Lo.Z)/Cell),int64(0),int64(0x1FFFFF)));
            const uint64 Key=IX|(IY<<21)|(IZ<<42);int32* Found=Cells.Find(Key);int32 N;
            if(Found)N=*Found;else{N=Cnt.Num();Cells.Add(Key,N);Cnt.Add(0);Sum.AddZeroed(3);}
            Map[V]=N;++Cnt[N];Sum[N*3]+=P[V*3];Sum[N*3+1]+=P[V*3+1];Sum[N*3+2]+=P[V*3+2];
        }
        OutIdx.Reset();TSet<FIntVector> Seen;
        for(int32 T=0;T+2<Idx.Num();T+=3) {
            const int32 A=Map[Idx[T]],B=Map[Idx[T+1]],C=Map[Idx[T+2]];if(A==B||B==C||A==C)continue;
            int32 S0=FMath::Min3(A,B,C),S2=FMath::Max3(A,B,C),S1=A+B+C-S0-S2;bool bDup=false;Seen.Add(FIntVector(S0,S1,S2),&bDup);if(bDup)continue;
            OutIdx.Add(A);OutIdx.Add(B);OutIdx.Add(C);
        }
        if(OutIdx.Num()/3>MaxTris&&Iter<39)continue;
        // compact: keep only used cells
        TArray<int32> Remap;Remap.Init(-1,Cnt.Num());OutP.Reset();
        for(uint32& I:OutIdx){if(Remap[I]<0){Remap[I]=OutP.Num()/3;OutP.Add(float(Sum[I*3]/Cnt[I]));OutP.Add(float(Sum[I*3+1]/Cnt[I]));OutP.Add(float(Sum[I*3+2]/Cnt[I]));}I=uint32(Remap[I]);}
        return OutIdx.Num()>0?Cell:0;
    }
    return 0;
}

bool WriteShapeMeshes() {
    FParse::Value(FCommandLine::Get(),TEXT("TTShapeMaxTris="),ShapeMaxTris);ShapeMaxTris=FMath::Clamp(ShapeMaxTris,12,1000000);
    const FString SDir=Dir/TEXT("shapes");IFileManager::Get().MakeDirectory(*SDir,true);
    TUniquePtr<FArchive> Bin(IFileManager::Get().CreateFileWriter(*(SDir/TEXT("meshes.bin"))));if(!Bin)return false;
    TMap<const UStaticMesh*,int32> Ids;TArray<TSharedPtr<FJsonValue>> MeshList,CompList;int64 Offset=0;
    for(int32 CI=0;CI<Comps.Num();++CI) {
        const FComp& R=Comps[CI];auto* S=Cast<UStaticMeshComponent>(R.C.Get());
        if(!S||!R.bPieces||R.bInstanceInfo||!R.Local.IsValid)continue;
        const FClass* K=ClassById(R.Class);if(K&&K->bBox)continue;
        UStaticMesh* M=S->GetStaticMesh();if(!M)continue;
        int32 Id=-1;
        if(const int32* Found=Ids.Find(M))Id=*Found;
        else {
            const FStaticMeshRenderData* RD=M->GetRenderData();
            if(RD&&RD->LODResources.Num()>0) {
                int32 Lod=RD->LODResources.Num()-1;
                for(int32 L=0;L<RD->LODResources.Num();++L)if(int32(RD->LODResources[L].GetNumTriangles())<=ShapeMaxTris){Lod=L;break;}
                const FStaticMeshLODResources& LR=RD->LODResources[Lod];
                const FPositionVertexBuffer& PB=LR.VertexBuffers.PositionVertexBuffer;
                int32 NV=int32(PB.GetNumVertices());TArray<uint32> Idx;
                if(NV>0&&const_cast<FPositionVertexBuffer&>(PB).GetVertexData()!=nullptr){LR.IndexBuffer.GetCopy(Idx);}
                int32 NT=Idx.Num()/3;
                if(NV>0&&NT>0) {
                    TArray<float> P;P.SetNumUninitialized(NV*3);
                    for(int32 V=0;V<NV;++V){const FVector3f X=PB.VertexPosition(V);P[V*3]=X.X/100.f;P[V*3+1]=X.Y/100.f;P[V*3+2]=X.Z/100.f;}
                    Idx.SetNum(NT*3);bool Bad=false;for(uint32 I:Idx)if(int64(I)>=NV){Bad=true;break;}
                    double CellM=0;int32 SourceTris=NT;
                    if(!Bad&&NT>ShapeMaxTris) {   // single-LOD mesh over the cap: cluster-decimate (silhouette error ~ one cell)
                        TArray<float> DP;TArray<uint32> DI;CellM=ShapeClusterDecimate(P,Idx,ShapeMaxTris,DP,DI);
                        if(CellM>0){P=MoveTemp(DP);Idx=MoveTemp(DI);NV=P.Num()/3;NT=Idx.Num()/3;}
                    }
                    if(!Bad) {
                        Id=MeshList.Num();
                        auto O=MakeShared<FJsonObject>();O->SetNumberField(TEXT("id"),Id);O->SetStringField(TEXT("mesh"),M->GetPathName());O->SetNumberField(TEXT("lod"),Lod);
                        O->SetNumberField(TEXT("lods"),RD->LODResources.Num());O->SetNumberField(TEXT("vertices"),NV);O->SetNumberField(TEXT("triangles"),NT);
                        O->SetNumberField(TEXT("vertex_offset"),double(Offset));Bin->Serialize(P.GetData(),int64(P.Num())*sizeof(float));Offset+=int64(P.Num())*sizeof(float);
                        O->SetNumberField(TEXT("index_offset"),double(Offset));Bin->Serialize(Idx.GetData(),int64(Idx.Num())*sizeof(uint32));Offset+=int64(Idx.Num())*sizeof(uint32);
                        O->SetBoolField(TEXT("nanite_fallback"),M->HasValidNaniteData());O->SetNumberField(TEXT("source_triangles"),SourceTris);O->SetNumberField(TEXT("decimation_cell_m"),CellM);
                        MeshList.Add(MakeShared<FJsonValueObject>(O));ShapeTriangles+=NT;
                    }
                }
            }
            Ids.Add(M,Id);
        }
        if(Id<0)continue;
        auto O=MakeShared<FJsonObject>();O->SetNumberField(TEXT("component"),CI);O->SetNumberField(TEXT("mesh"),Id);
        O->SetArrayField(TEXT("box_center_m"),Vec3Json(R.Local.GetCenter(),.01));O->SetArrayField(TEXT("box_extent_m"),Vec3Json(R.Local.GetExtent(),.01));
        CompList.Add(MakeShared<FJsonValueObject>(O));
    }
    Bin->Flush();const bool BinOk=!Bin->IsError();Bin.Reset();
    ShapeMeshes=MeshList.Num();ShapeComponents=CompList.Num();ShapeBytes=Offset;
    auto Root=MakeShared<FJsonObject>();Root->SetStringField(TEXT("format"),TEXT("truthtracks_shape_meshes_v1"));
    Root->SetStringField(TEXT("layout"),TEXT("meshes.bin: per mesh, float32 x 3 per vertex (component local x forward, y right, z up; metres) at vertex_offset, then uint32 x 3 per triangle at index_offset (bytes)"));
    Root->SetStringField(TEXT("placement"),TEXT("enu = center + sum_k axis_k * scale_k * (v_k - box_center_m_k), scale_k = half_k / box_extent_m_k, with center/axes/half from pieces_static.csv / pieces_dynamic.csv rows of the same component"));
    Root->SetNumberField(TEXT("max_triangles"),ShapeMaxTris);Root->SetArrayField(TEXT("meshes"),MeshList);Root->SetArrayField(TEXT("components"),CompList);
    bShapesOk=BinOk&&SaveShapeJson(Root,SDir/TEXT("meshes.json"));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SHAPES_MESHES ok=%d meshes=%d components=%d triangles=%lld bytes=%lld"),bShapesOk?1:0,ShapeMeshes,ShapeComponents,ShapeTriangles,ShapeBytes);
    return bShapesOk;
}

// ---------------------------------------------------------------- radar line of sight
bool InitRadarView(ATruthSimulation& S) {
    FString Path,Look,ClassList;bRadar=false;
    static const TCHAR* DefaultClasses[]={TEXT("car"),TEXT("van"),TEXT("truck"),TEXT("bus"),TEXT("motorcycle"),TEXT("other_vehicle"),TEXT("boat"),TEXT("aircraft"),TEXT("train"),TEXT("trailer")};
    RadarClasses.Reset();
    if(FParse::Value(FCommandLine::Get(),TEXT("TTRadarClasses="),ClassList,false))ClassList.ParseIntoArray(RadarClasses,TEXT(","));
    else for(const TCHAR* C:DefaultClasses)RadarClasses.Add(C);
    if(FParse::Value(FCommandLine::Get(),TEXT("TTRadarGeometry="),Path)) {
        FString Text;TSharedPtr<FJsonObject> Root;
        if(!FFileHelper::LoadFileToString(Text,*Path)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Root)||!Root){RadarError=TEXT("radar geometry unreadable: ")+Path;return false;}
        const TArray<TSharedPtr<FJsonValue>>* Samples=nullptr;
        if(Root->TryGetArrayField(TEXT("samples"),Samples))for(const auto& V:*Samples) {
            const auto O=V->AsObject();const TArray<TSharedPtr<FJsonValue>>* P=nullptr;if(!O||!O->TryGetArrayField(TEXT("radar_enu_m"),P)||P->Num()!=3)continue;
            FRadarSample X;X.T=O->GetNumberField(TEXT("time_s"));X.P=FVector((*P)[0]->AsNumber(),(*P)[1]->AsNumber(),(*P)[2]->AsNumber());RadarSamples.Add(X);
        }
        RadarSamples.Sort([](const FRadarSample& A,const FRadarSample& B){return A.T<B.T;});
        if(RadarSamples.Num()==0){RadarError=TEXT("radar geometry has no samples (samples[].time_s, samples[].radar_enu_m)");return false;}
        FFileHelper::SaveStringToFile(Text,*(Dir/TEXT("radar_geometry.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
        RadarSource=TEXT("geometry_file");
    } else if(FParse::Value(FCommandLine::Get(),TEXT("TTRadarLook="),Look,false)) {
        TArray<FString> P;Look.ParseIntoArray(P,TEXT(","));if(P.Num()!=2){RadarError=TEXT("-TTRadarLook=<azimuth_deg>,<elevation_deg>");return false;}
        const double Az=FMath::DegreesToRadians(FCString::Atod(*P[0])),El=FMath::DegreesToRadians(FCString::Atod(*P[1]));
        RadarLook=FVector(FMath::Sin(Az)*FMath::Cos(El),FMath::Cos(Az)*FMath::Cos(El),FMath::Sin(El));RadarSource=TEXT("look_direction");
    } else return true;   // not requested
    FParse::Value(FCommandLine::Get(),TEXT("TTRadarViewPx="),RadarPx);RadarPx=FMath::Clamp(RadarPx,64,4096);
    FParse::Value(FCommandLine::Get(),TEXT("TTRadarEvery="),RadarEvery);RadarEvery=FMath::Max(1,RadarEvery);
    FParse::Value(FCommandLine::Get(),TEXT("TTRadarMinRes="),RadarMinRes);RadarMinRes=FMath::Max(.01,RadarMinRes);
    FParse::Value(FCommandLine::Get(),TEXT("TTRadarStandoff="),RadarStandoff);RadarStandoff=FMath::Clamp(RadarStandoff,50.,2500.);
    WaterComps.Reset();RadarGroups.Reset();
    TSet<int32> WaterIds,TargetIds;
    for(const TCHAR* W:{TEXT("water_sea"),TEXT("water_inland"),TEXT("water_lake"),TEXT("water_river")})if(ByName.Contains(W))WaterIds.Add(ClassId(W));
    for(const FString& C:RadarClasses)if(ByName.Contains(C.TrimStartAndEnd()))TargetIds.Add(ClassId(C.TrimStartAndEnd()));
    for(int32 CI=0;CI<Comps.Num();++CI) {
        const FComp& R=Comps[CI];if(!R.C.IsValid())continue;
        if(WaterIds.Contains(R.Class))WaterComps.Add(CI);
        else if(TargetIds.Contains(R.Class)&&!R.Group.IsEmpty()&&!R.C->IsA<UInstancedStaticMeshComponent>())RadarGroups.FindOrAdd(R.Group).Add(CI);
    }
    RadarRT.Reset(NewObject<UTextureRenderTarget2D>(&S));RadarRT->RenderTargetFormat=RTF_RGBA32f;RadarRT->InitAutoFormat(RadarPx,RadarPx);RadarRT->UpdateResourceImmediate(true);
    RadarCap.Reset(NewObject<USceneCaptureComponent2D>(&S));
    if(S.GetRootComponent())RadarCap->SetupAttachment(S.GetRootComponent());
    RadarCap->SetUsingAbsoluteLocation(true);RadarCap->SetUsingAbsoluteRotation(true);RadarCap->SetUsingAbsoluteScale(true);RadarCap->RegisterComponent();
    RadarCap->ProjectionType=ECameraProjectionMode::Orthographic;RadarCap->bAutoCalculateOrthoPlanes=false;RadarCap->bUpdateOrthoPlanes=false;
    RadarCap->bOverride_CustomNearClippingPlane=true;RadarCap->CustomNearClippingPlane=1.f;RadarCap->bCaptureEveryFrame=false;RadarCap->bCaptureOnMovement=false;
    RadarCap->TextureTarget=RadarRT.Get();RadarCap->LODDistanceFactor=.01f;RadarCap->CaptureSource=SCS_SceneDepth;
    IFileManager::Get().MakeDirectory(*(Dir/TEXT("radar_view")),true);
    bRadar=true;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_RADAR_VIEW source=%s targets=%d water_components=%d px=%d every=%d"),*RadarSource,RadarGroups.Num(),WaterComps.Num(),RadarPx,RadarEvery);
    return true;
}
bool RadarPosition(double T,FVector& P) const {
    if(RadarSamples.Num()==0)return false;
    if(T<=RadarSamples[0].T){P=RadarSamples[0].P;return true;}
    for(int32 I=1;I<RadarSamples.Num();++I)if(T<=RadarSamples[I].T){
        const double A=(T-RadarSamples[I-1].T)/FMath::Max(1e-12,RadarSamples[I].T-RadarSamples[I-1].T);P=FMath::Lerp(RadarSamples[I-1].P,RadarSamples[I].P,A);return true;}
    P=RadarSamples.Last().P;return true;
}
static void RunLengths(const TArray<uint8>& Mask,TArray<TSharedPtr<FJsonValue>>& Out) {   // row-major, first run = zeros
    uint8 Cur=0;int32 Run=0;
    for(uint8 V:Mask){if(V!=Cur){Out.Add(MakeShared<FJsonValueNumber>(Run));Run=0;Cur=V;}++Run;}
    Out.Add(MakeShared<FJsonValueNumber>(Run));
}
void CaptureRadarView(ATruthSimulation& S,int32 Frame) {
    if(!bRadar||!RadarCap||!RadarRT||Frame%RadarEvery!=0)return;
    const double T=S.DatasetTimeS;FVector RadarEnu;const bool HavePos=RadarPosition(T,RadarEnu);
    TArray<TWeakObjectPtr<UPrimitiveComponent>> Water;for(int32 CI:WaterComps)if(Comps[CI].C.IsValid())Water.Add(Comps[CI].C);
    TArray<TSharedPtr<FJsonValue>> Targets;const double Far=262000.*.999;
    TArray<FLinearColor> A,W,F;
    for(const auto& G:RadarGroups) {
        FBox WB(ForceInit);TArray<TWeakObjectPtr<UPrimitiveComponent>> Show;
        for(int32 CI:G.Value){UPrimitiveComponent* C=Comps[CI].C.Get();if(!C||!C->IsRegistered()||!C->IsVisible()||C->GetComponentLocation().Z<-1e6)continue;
            const FBox B=C->Bounds.GetBox();if(!B.IsValid||B.GetExtent().GetMax()<1.)continue;WB+=B;Show.Add(C);}
        if(!WB.IsValid||Show.Num()==0)continue;
        const FVector CtrU=WB.GetCenter(),CtrE=Enu(CtrU);
        const FVector LosE=HavePos?(RadarEnu-CtrE).GetSafeNormal():RadarLook;
        auto O=MakeShared<FJsonObject>();O->SetStringField(TEXT("group"),G.Key);
        const FClass* K=ClassById(Comps[G.Value[0]].Class);O->SetStringField(TEXT("class"),K?K->Name:FString());
        O->SetArrayField(TEXT("los_enu"),Vec3Json(LosE));
        if(LosE.Z<=.0017){O->SetBoolField(TEXT("below_horizon"),true);O->SetNumberField(TEXT("visible_fraction"),0);Targets.Add(MakeShared<FJsonValueObject>(O));continue;}
        const FVector LosU(LosE.X,-LosE.Y,LosE.Z);
        const FVector Loc=CtrU+LosU*RadarStandoff*100.;
        RadarCap->SetWorldLocationAndRotation(Loc,FRotationMatrix::MakeFromX(-LosU).Rotator());
        const FVector Right=RadarCap->GetRightVector(),Up=RadarCap->GetUpVector();
        double HalfR=0,HalfU=0;for(int32 I=0;I<8;++I){const FVector Q=FVector(I&1?WB.Max.X:WB.Min.X,I&2?WB.Max.Y:WB.Min.Y,I&4?WB.Max.Z:WB.Min.Z)-CtrU;
            HalfR=FMath::Max(HalfR,FMath::Abs(FVector::DotProduct(Q,Right)));HalfU=FMath::Max(HalfU,FMath::Abs(FVector::DotProduct(Q,Up)));}
        const double Width=FMath::Max(2.*(FMath::Max(HalfR,HalfU)+RadarMargin*100.),RadarPx*RadarMinRes*100.);
        RadarCap->OrthoWidth=float(Width);const double Res=Width/RadarPx;   // cm per pixel
        auto Pass=[&](ESceneCapturePrimitiveRenderMode Mode,const TArray<TWeakObjectPtr<UPrimitiveComponent>>& Only,TArray<FLinearColor>& Px) {
            RadarCap->PrimitiveRenderMode=Mode;RadarCap->ShowOnlyComponents=Only;RadarCap->CaptureScene();++RadarCaptures;
            RadarRT->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Px);return Px.Num()==RadarPx*RadarPx;
        };
        TArray<TWeakObjectPtr<UPrimitiveComponent>> ShowW=Show;ShowW.Append(Water);const TArray<TWeakObjectPtr<UPrimitiveComponent>> None;
        if(!Pass(ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList,Show,A)||
           !(Water.Num()?Pass(ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList,ShowW,W):true)||
           !Pass(ESceneCapturePrimitiveRenderMode::PRM_RenderScenePrimitives,None,F)){RadarError=TEXT("radar capture readback failed");continue;}
        const double Tol=10.;   // cm: the same surface renders the same depth in all passes
        int32 X0=RadarPx,Y0=RadarPx,X1=-1,Y1=-1;int64 Amodal=0,Modal=0,Submerged=0;
        TArray<uint8> MA,MM;MA.SetNumZeroed(RadarPx*RadarPx);MM.SetNumZeroed(RadarPx*RadarPx);
        for(int32 I=0;I<RadarPx*RadarPx;++I) {
            const float a=A[I].R;if(!(a>0.f&&a<Far))continue;
            if(Water.Num()){const float w=W[I].R;if(w>0.f&&w<a-Tol){++Submerged;continue;}}
            MA[I]=1;++Amodal;const int32 X=I%RadarPx,Y=I/RadarPx;X0=FMath::Min(X0,X);Y0=FMath::Min(Y0,Y);X1=FMath::Max(X1,X);Y1=FMath::Max(Y1,Y);
            const float f=F[I].R;if(!(f>0.f&&f<a-Tol)){MM[I]=1;++Modal;}
        }
        O->SetArrayField(TEXT("capture_origin_enu_m"),Vec3Json(Enu(Loc)));O->SetArrayField(TEXT("right_enu"),Vec3Json(EnuDir(Right)));
        O->SetArrayField(TEXT("up_enu"),Vec3Json(EnuDir(Up)));O->SetArrayField(TEXT("forward_enu"),Vec3Json(-LosE));
        O->SetNumberField(TEXT("pixel_m"),Res/100.);O->SetNumberField(TEXT("size_px"),RadarPx);O->SetNumberField(TEXT("standoff_m"),RadarStandoff);
        if(HavePos)O->SetArrayField(TEXT("radar_enu_m"),Vec3Json(RadarEnu));
        O->SetNumberField(TEXT("amodal_px"),double(Amodal));O->SetNumberField(TEXT("modal_px"),double(Modal));O->SetNumberField(TEXT("submerged_px"),double(Submerged));
        O->SetNumberField(TEXT("visible_fraction"),Amodal?double(Modal)/double(Amodal):0.);
        if(Amodal) {
            const int32 CW=X1-X0+1,CH=Y1-Y0+1;TArray<uint8> CA,CM;CA.Reserve(CW*CH);CM.Reserve(CW*CH);
            for(int32 Y=Y0;Y<=Y1;++Y)for(int32 X=X0;X<=X1;++X){CA.Add(MA[Y*RadarPx+X]);CM.Add(MM[Y*RadarPx+X]);}
            TArray<TSharedPtr<FJsonValue>> Crop;for(int32 V:{X0,Y0,CW,CH})Crop.Add(MakeShared<FJsonValueNumber>(V));O->SetArrayField(TEXT("crop_xywh"),Crop);
            TArray<TSharedPtr<FJsonValue>> RA,RM;RunLengths(CA,RA);RunLengths(CM,RM);O->SetArrayField(TEXT("amodal_rle"),RA);O->SetArrayField(TEXT("modal_rle"),RM);
        }
        Targets.Add(MakeShared<FJsonValueObject>(O));++RadarTargetFrames;
    }
    auto Root=MakeShared<FJsonObject>();Root->SetStringField(TEXT("format"),TEXT("truthtracks_radar_view_v1"));Root->SetNumberField(TEXT("frame"),Frame);
    Root->SetNumberField(TEXT("time_s"),T);Root->SetStringField(TEXT("source"),RadarSource);if(!HavePos)Root->SetArrayField(TEXT("look_enu"),Vec3Json(RadarLook));
    Root->SetStringField(TEXT("pixel_centre"),TEXT("p_enu = capture_origin + right * (x + 0.5 - size/2) * pixel_m + up * (size/2 - (y + 0.5)) * pixel_m (crop offsets included)"));
    Root->SetArrayField(TEXT("targets"),Targets);
    if(SaveShapeJson(Root,Dir/TEXT("radar_view")/FString::Printf(TEXT("%06d.json"),Frame)))++RadarFrames;
}
void FinishShapes(const TSharedRef<FJsonObject>& M) {
    auto Sh=MakeShared<FJsonObject>();Sh->SetBoolField(TEXT("ok"),bShapesOk);Sh->SetNumberField(TEXT("meshes"),ShapeMeshes);Sh->SetNumberField(TEXT("components"),ShapeComponents);
    Sh->SetNumberField(TEXT("triangles"),double(ShapeTriangles));Sh->SetNumberField(TEXT("max_triangles"),ShapeMaxTris);Sh->SetStringField(TEXT("index"),TEXT("shapes/meshes.json"));
    M->SetObjectField(TEXT("shape_meshes"),Sh);
    if(bRadar||!RadarError.IsEmpty()) {
        auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("source"),RadarSource);R->SetNumberField(TEXT("frames"),RadarFrames);R->SetNumberField(TEXT("every"),RadarEvery);
        R->SetNumberField(TEXT("targets"),RadarGroups.Num());R->SetNumberField(TEXT("target_frames"),double(RadarTargetFrames));R->SetNumberField(TEXT("captures"),double(RadarCaptures));
        R->SetNumberField(TEXT("size_px"),RadarPx);R->SetNumberField(TEXT("min_pixel_m"),RadarMinRes);R->SetNumberField(TEXT("standoff_m"),RadarStandoff);
        R->SetNumberField(TEXT("water_components"),WaterComps.Num());if(!RadarError.IsEmpty())R->SetStringField(TEXT("error"),RadarError);
        M->SetObjectField(TEXT("radar_view"),R);
    }
    if(RadarCap){RadarCap->DestroyComponent();RadarCap.Reset();}RadarRT.Reset();bRadar=false;
}
