v35採用モデルの寸法・物理パラメータ

総質量:9.282282884kg。USD剛体リンク数:58、駆動関節数:6。
urdf_zero / visual: 全高740.663mm、全幅400.000mm、前後長244.604mm。
urdf_zero / collision: 全高740.663mm、全幅400.000mm、前後長244.604mm。
experiment_start_state0 / visual: 全高736.783mm、全幅400.051mm、前後長248.086mm。
experiment_start_state0 / collision: 全高736.783mm、全幅400.051mm、前後長248.086mm。

寸法の基準
URDF原点姿勢は6駆動関節を全て0rad、waist_linkを基準姿勢とした外接寸法。実験開始姿勢は保存した接地済み姿勢bankのstate0で、rootの位置/姿勢と6関節角を含める。寸法は姿勢で変化する。visualは表示メッシュ、collisionは衝突メッシュ頂点の外接範囲。接触オフセットによる膨張は含めない。

リンク物性
link_physical_parameters.csvに全58リンクを保存。質量kg、重心位置m、慣性kg·m²。com_x/y/zは各リンクのローカル原点から見た重心。全リンク共通座標ではない。姿勢名付きCOM列はその姿勢で共通座標へ変換した値。
慣性Ixx,Iyy,Izz,Ixy,Ixz,Iyzは重心まわり・リンク座標軸での慣性テンソル。主慣性モーメントとprincipalAxes quaternion(w,x,y,z)も併記。リンク原点まわりの慣性とは異なる。
これは保存USDに設定されている数値で、実機の実測値やCAD値の正しさを保証するものではない。固定接続の各部品リンクを含み、PhysXの固定リンク統合後の剛体数とは区別する。

関節
controlled_joint_limits.csvに6駆動関節の範囲を度/radで保存。joint_limits_all.csvには固定/無効関節も含めて保存。axis_tokenは関節フレームの軸で、胴体全体の軸や解剖学的ロール/ピッチとそのまま同一視しない。角度の原点は採用URDF原点。
